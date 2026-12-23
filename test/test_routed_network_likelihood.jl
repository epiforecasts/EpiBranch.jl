# Tests for the RoutedNetwork pairwise survival likelihood: the per-route
# infection layer read out of a simulation, the exact simulate → loglikelihood
# round trip with several routes and a lapsing removal gated to one of them,
# a vaccination's change in susceptibility evaluated across every route, and
# the error paths for what it does not yet evaluate.

struct _CommunityShield <: EpiBranch.AbstractIntervention
    route::Symbol
end
EpiBranch.has_effect(::_CommunityShield) = true
EpiBranch.infection_likelihood_compatible(::_CommunityShield) = true
EpiBranch.removal_gap_host_times(::_CommunityShield) = (:_community_shield,)
EpiBranch.risk_applies(s::_CommunityShield, route) =
    s.route === :any || (route !== nothing && route.name === s.route)

# Households of `hs` as cliques, and a ring of community contacts (each
# linked to its `k` nearest neighbours either side) over the same `nh * hs`
# people.
function _routed_adjacency(nh, hs, k = 2)
    n = nh * hs
    hh = [Int[] for _ in 1:n]
    for h in 0:(nh - 1), i in (h * hs + 1):(h * hs + hs), j in (h * hs + 1):(h * hs + hs)
        i != j && push!(hh[i], j)
    end
    return hh, ring_adjacency(n, k)
end

@testset "RoutedNetwork likelihood" begin
    @testset "routed_network_infections reads one window per route" begin
        hh, comm = _routed_adjacency(20, 4)
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = Weibull(1.5, 4.0), reach = hh),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(10.0), reach = comm),
        ]
        m = ModelSpec(RoutedNetwork(windows); progression = _sir(8.0))
        state = simulate(m; n_initial = 2, rng = StableRNG(1))
        data = routed_network_infections(state, m)

        @test data isa RoutedNetworkInfections
        @test data isa InfectionLayer
        @test length(data) == 80
        @test data.route_names == [:household, :community]
        @test data.contacts == [hh, comm]

        infected = findall(!isnan, data.infection_time)
        @test !isempty(infected)
        for (r, w) in enumerate(windows), i in infected
            ind = individuals(state)[i]
            @test data.infectious_time[r][i] == window_open(ind, w)
            @test data.removal_time[r][i] == window_close(ind, w, ())
        end
        @test_throws ArgumentError EpiBranch.contact_structure(data)
    end

    @testset "pairwise_surv_loglik, the bare process and ModelSpec agree" begin
        hh, comm = _routed_adjacency(30, 4)
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = Weibull(1.5, 4.0), reach = hh),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(10.0), reach = comm),
        ]
        process = RoutedNetwork(windows)
        m = ModelSpec(process; progression = _sir(8.0))
        data = routed_network_infections(simulate(m; n_initial = 3, rng = StableRNG(2)), m)

        direct = pairwise_surv_loglik(windows, data)
        @test isfinite(direct)
        @test loglikelihood(data, process) == direct
        @test loglikelihood(data, m) == direct

        @test_throws ArgumentError pairwise_surv_loglik(windows[1:1], data)
        @test_throws ArgumentError pairwise_surv_loglik(reverse(windows), data)
    end

    @testset "a per-edge route kernel's own parameter type is still found" begin
        # A per-edge kernel has no `partype` of its own to read directly, unlike
        # a shared distribution, so `_route_kernel_partype` must probe an actual
        # edge of the route instead. The household route here is resolved pair
        # by pair for the same reason, rather than through one distribution.
        hh, comm = _routed_adjacency(20, 4)
        per_edge = [
            [Exponential(0.2 + 0.1 * mod1(i + k, 5)) for k in eachindex(hh[i])]
                for i in eachindex(hh)
        ]
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = per_edge, reach = hh),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(10.0), reach = comm),
        ]
        process = RoutedNetwork(windows)
        m = ModelSpec(process; progression = _sir(8.0))
        data = routed_network_infections(simulate(m; n_initial = 3, rng = StableRNG(11)), m)

        direct = pairwise_surv_loglik(windows, data)
        @test isfinite(direct)
        @test loglikelihood(data, process) == direct
    end

    @testset "a route kernel past its truncation bound has zero hazard, not NaN" begin
        hh, comm = _routed_adjacency(20, 4)
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = Weibull(1.5, 4.0), reach = hh),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(10.0), reach = comm),
        ]
        m = ModelSpec(RoutedNetwork(windows); progression = _sir(8.0))
        data = routed_network_infections(simulate(m; n_initial = 3, rng = StableRNG(2)), m)
        cut = [
            RouteWindow(
                :household; until = (:recovered,),
                kernel = truncated(Weibull(1.5, 4.0), 0.0, 0.5), reach = hh
            ),
            windows[2],
        ]
        @test !isnan(pairwise_surv_loglik(cut, data))
    end

    @testset "a community hazard per node matches a shared one when all equal" begin
        hh, comm = _routed_adjacency(30, 4)
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = Weibull(1.5, 4.0), reach = hh),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(10.0), reach = comm),
        ]
        shared = ModelSpec(
            RoutedNetwork(windows; introductions = IntroductionHazard(rate = 0.01, until = 20.0));
            progression = _sir(8.0)
        )
        per_node = ModelSpec(
            RoutedNetwork(windows; introductions = IntroductionHazard(rate = fill(0.01, 120), until = 20.0));
            progression = _sir(8.0)
        )
        a = simulate(shared; rng = StableRNG(4))
        b = simulate(per_node; rng = StableRNG(4))
        @test [i.infection_time for i in individuals(a)] ==
            [i.infection_time for i in individuals(b)]
        data = routed_network_infections(a, shared)
        @test loglikelihood(data, per_node) ≈ loglikelihood(data, shared)
        # a node without a community hazard has no external term
        silent = [0.0; fill(0.01, 119)]
        @test pairwise_surv_loglik(windows, data; external_hazard = silent) !=
            loglikelihood(data, shared)
        @test_throws DimensionMismatch RoutedNetwork(
            windows; introductions = IntroductionHazard(rate = fill(0.01, 119), until = 20.0)
        )
    end

    @testset "simulate → loglikelihood recovers both routes' kernel scales jointly" begin
        # survival sums the two routes' hazards and the event term is a
        # log-sum-exp across them: fitting both scales at once is the sharpest
        # check that the combination (not just each route alone) is right.
        true_household, true_community = 3.0, 6.0
        hh, comm = _routed_adjacency(250, 4)
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = Exponential(true_household), reach = hh),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(true_community), reach = comm),
        ]
        m = ModelSpec(RoutedNetwork(windows); progression = _sir(8.0))
        state = simulate(m; n_initial = 5, rng = StableRNG(3))
        data = routed_network_infections(state, m)
        @test count(!isnan, data.infection_time) > 300

        g(θ) = pairwise_surv_loglik(
            [
                RouteWindow(:household; until = (:recovered,), kernel = Exponential(exp(θ[1])), reach = hh),
                RouteWindow(:community; until = (:recovered,), kernel = Exponential(exp(θ[2])), reach = comm),
            ],
            data
        )
        θ = [log(true_household), log(true_community)]
        θhat, se = _newton_mle_joint(g, θ)
        @test all(abs.(θhat - θ) .< 3 .* se)
    end

    @testset "a lapsing isolation takes exposure out of every route" begin
        # `Isolation(duration = 7.0)` releases rather than permanently removing,
        # so the window stays open and the stretch is read from `host_times`.
        true_household, true_community = 3.0, 6.0
        hh, comm = _routed_adjacency(300, 4)
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = Exponential(true_household), reach = hh),
            RouteWindow(
                :community; until = (:recovered,),
                kernel = Exponential(true_community), reach = comm
            ),
        ]
        clinical = clinical_presentation(
            incubation_period = LogNormal(1.0, 0.3), prob_asymptomatic = 0.0
        )
        iso = Isolation(
            delay = Exponential(1.5),
            test_sensitivity = 1.0, duration = 7.0
        )
        m = ModelSpec(
            RoutedNetwork(windows); progression = _sir(10.0),
            interventions = [iso], attributes = clinical
        )
        state = simulate(m; n_initial = 5, rng = StableRNG(4))
        data = routed_network_infections(state, m)
        @test haskey(data.host_times, EpiBranch.REMOVAL_STRETCHES_KEY)
        @test any(!ismissing, data.host_times[EpiBranch.REMOVAL_STRETCHES_KEY])
        # a lapsing isolation never permanently closes a window; the stretch it
        # records takes the exposure out instead, so both routes close at the
        # same recovery time
        infected = findall(!isnan, data.infection_time)
        @test data.removal_time[1][infected] == data.infection_time[infected] .+ 10.0
        @test data.removal_time[2][infected] == data.infection_time[infected] .+ 10.0

        g(θ) = pairwise_surv_loglik(
            [
                RouteWindow(:household; until = (:recovered,), kernel = Exponential(exp(θ[1])), reach = hh),
                RouteWindow(
                    :community; until = (:recovered,),
                    kernel = Exponential(exp(θ[2])), reach = comm
                ),
            ],
            data
        )
        θ = [log(true_household), log(true_community)]
        θhat, se = _newton_mle_joint(g, θ)
        @test all(abs.(θhat - θ) .< 3 .* se)
    end

    @testset "an OnRoutes-wrapped intervention is refused, not fitted as if it cut every route" begin
        hh, comm = _routed_adjacency(30, 4)
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = Exponential(3.0), reach = hh),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(6.0), reach = comm),
        ]
        clinical = clinical_presentation(
            incubation_period = LogNormal(1.0, 0.3), prob_asymptomatic = 0.0
        )
        for iso in (
                Isolation(delay = Exponential(1.5), test_sensitivity = 1.0, duration = Inf),
                Isolation(delay = Exponential(1.5), test_sensitivity = 1.0, duration = 7.0),
            )
            m = ModelSpec(
                RoutedNetwork(windows); progression = _sir(10.0),
                interventions = [OnRoutes(iso, (:community,))], attributes = clinical
            )
            data = routed_network_infections(simulate(m; n_initial = 3, rng = StableRNG(4)), m)
            @test_throws ArgumentError loglikelihood(data, m)
        end
    end

    @testset "an OnRoutes naming every route is refused too" begin
        hh, comm = _routed_adjacency(30, 4)
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = Exponential(3.0), reach = hh),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(6.0), reach = comm),
        ]
        clinical = clinical_presentation(
            incubation_period = LogNormal(1.0, 0.3), prob_asymptomatic = 0.0
        )
        iso = Isolation(delay = Exponential(1.5), test_sensitivity = 1.0, duration = Inf)
        m = ModelSpec(
            RoutedNetwork(windows); progression = _sir(10.0),
            interventions = [OnRoutes(iso, (:household, :community))], attributes = clinical
        )
        data = routed_network_infections(simulate(m; n_initial = 3, rng = StableRNG(4)), m)
        @test_throws ArgumentError loglikelihood(data, m)
    end

    @testset "an intervention of its own that narrows risk_applies to one route is refused" begin
        hh, comm = _routed_adjacency(30, 4)
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = Exponential(3.0), reach = hh),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(6.0), reach = comm),
        ]
        clinical = clinical_presentation(
            incubation_period = LogNormal(1.0, 0.3), prob_asymptomatic = 0.0
        )
        function build(iv)
            m = ModelSpec(
                RoutedNetwork(windows); progression = _sir(10.0),
                interventions = [iv], attributes = clinical
            )
            return m, routed_network_infections(simulate(m; n_initial = 3, rng = StableRNG(4)), m)
        end
        m, data = build(_CommunityShield(:community))
        @test_throws ArgumentError loglikelihood(data, m)
        m, data = build(_CommunityShield(:any))
        @test isfinite(loglikelihood(data, m))
    end

    @testset "a leaky isolation thins every route's hazard in the likelihood" begin
        true_household, true_community = 3.0, 6.0
        hh, comm = _routed_adjacency(300, 4)
        LEAKY = EpiBranch.LEAKY_REMOVAL_STRETCHES_KEY
        mkwindows(θ) = [
            RouteWindow(:household; until = (:recovered,), kernel = Exponential(exp(θ[1])), reach = hh),
            RouteWindow(
                :community; until = (:recovered,),
                kernel = Exponential(exp(θ[2])), reach = comm
            ),
        ]
        clinical = clinical_presentation(
            incubation_period = LogNormal(1.0, 0.3), prob_asymptomatic = 0.0
        )
        iso = Isolation(
            delay = Exponential(1.5),
            test_sensitivity = 1.0, duration = 7.0,
            post_isolation_transmission = 0.5
        )
        θ = [log(true_household), log(true_community)]
        m = ModelSpec(
            RoutedNetwork(mkwindows(θ)); progression = _sir(10.0),
            interventions = [iso], attributes = clinical
        )
        state = simulate(m; n_initial = 5, rng = StableRNG(4))
        data = routed_network_infections(state, m)
        @test haskey(data.host_times, LEAKY)
        @test any(!ismissing, data.host_times[LEAKY])

        stripped = RoutedNetworkInfections(
            data.route_names, data.contacts, data.infectious_time, data.removal_time,
            data.infection_time, data.is_index;
            community_end = data.community_end, followup_end = data.followup_end,
            host_times = Base.structdiff(data.host_times, NamedTuple{(LEAKY,)}((nothing,)))
        )
        @test !haskey(stripped.host_times, LEAKY)
        ll_leaky = pairwise_surv_loglik(mkwindows(θ), data)
        @test ll_leaky != pairwise_surv_loglik(mkwindows(θ), stripped)
        @test loglikelihood(data, m) == ll_leaky

        g(φ) = pairwise_surv_loglik(mkwindows(φ), data)
        θhat, se = _newton_mle_joint(g, θ)
        @test all(abs.(θhat - θ) .< 3 .* se)
    end

    @testset "construction validates its arguments" begin
        hh, comm = _routed_adjacency(5, 4)
        n = length(hh)
        ok = [[0.0 for _ in 1:n], [0.0 for _ in 1:n]]
        @test_throws ArgumentError RoutedNetworkInfections(
            [:household], [hh, comm], ok, ok, ok[1], falses(n)
        )
        @test_throws ArgumentError RoutedNetworkInfections(
            [:household, :community], [hh, comm], ok, ok, [0.0], falses(n)
        )
        @test_throws ArgumentError RoutedNetworkInfections(
            [:household, :community], [hh, hh[1:(end - 1)]], ok, ok, ok[1], falses(n)
        )
        out_of_range = [copy(c) for c in hh]
        push!(out_of_range[1], n + 1)
        @test_throws ArgumentError RoutedNetworkInfections(
            [:household, :community], [out_of_range, comm], ok, ok, ok[1], falses(n)
        )
    end

    @testset "a bare MassActionHazard is rejected; RoutedMassActionHazard reads one route" begin
        # two unconnected people on both routes, so only the external hazard
        # can contribute anything: 1 is a conditioned-on index case infectious on
        # the community route until 3; 2 is a secondary infected at 2.5, or at
        # the exact instant 1 is removed, which a pairwise row and mass action
        # must agree on (see the core likelihood's own boundary test)
        empty_contacts = [Int[], Int[]]
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = Exponential(1.0), reach = empty_contacts),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(1.0), reach = empty_contacts),
        ]
        make_data(t2) = RoutedNetworkInfections(
            [:household, :community], [empty_contacts, empty_contacts],
            [[0.0, NaN], [0.0, NaN]], [[3.0, Inf], [3.0, Inf]],
            [0.0, t2], [true, false]; community_end = 5.0
        )
        data = make_data(2.5)

        bare = MassActionHazard(; transmission_rate = 1.0, population_size = 5)
        @test_throws ArgumentError pairwise_surv_loglik(windows, data; external_hazard = bare)

        N = 5
        routed = RoutedMassActionHazard(
            :community, MassActionHazard(; transmission_rate = N, population_size = N)
        )
        @test pairwise_surv_loglik(windows, data; external_hazard = routed) ≈ -2.5
        # nobody is explained by an infector removed at that instant
        @test pairwise_surv_loglik(windows, make_data(3.0); external_hazard = routed) == -Inf

        @test_throws ArgumentError pairwise_surv_loglik(
            windows, data;
            external_hazard = RoutedMassActionHazard(
                :nonexistent, MassActionHazard(; transmission_rate = N, population_size = N)
            )
        )
    end

    @testset "seeded hosts are conditioned on" begin
        empty_contacts = [Int[], Int[]]
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = Exponential(1.0), reach = empty_contacts),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(1.0), reach = empty_contacts),
        ]
        args = (
            [:household, :community], [empty_contacts, empty_contacts],
            [[0.0, NaN], [0.0, NaN]], [[3.0, Inf], [3.0, Inf]],
            [0.0, 3.0], [true, false],
        )
        plain = RoutedNetworkInfections(args...; community_end = 5.0)
        seeded = RoutedNetworkInfections(args...; community_end = 5.0, seeded = [false, true])
        @test !any(EpiBranch.seeded_hosts(plain))
        @test EpiBranch.seeded_hosts(seeded) == [false, true]
        hazard = RoutedMassActionHazard(
            :community, MassActionHazard(; transmission_rate = 5, population_size = 5)
        )
        # a seeded host is taken as given and adds no term
        @test pairwise_surv_loglik(windows, seeded; external_hazard = hazard) >
            pairwise_surv_loglik(windows, plain; external_hazard = hazard)
        @test_throws ArgumentError RoutedNetworkInfections(args...; seeded = [true])
    end

    @testset "RoutedMassActionHazard rejected as a process's own external_hazard" begin
        # RoutedMassActionHazard, like the bare hazard it wraps, is read off an
        # outbreak's own infection record and cannot be simulated from; passing
        # it to RoutedNetwork's own `external_hazard` must fail the same clear
        # way a bare MassActionHazard does there, rather than falling through
        # to the generic calendar-schedule fallback's bare MethodError.
        hh, comm = _routed_adjacency(5, 4)
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = Exponential(1.0), reach = hh),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(1.0), reach = comm),
        ]
        routed = RoutedMassActionHazard(
            :community, MassActionHazard(; transmission_rate = 1.0, population_size = 5)
        )
        m = ModelSpec(
            RoutedNetwork(windows; introductions = IntroductionHazard(rate = routed, until = 10.0));
            progression = _sir(8.0)
        )
        @test_throws ArgumentError simulate(m; rng = StableRNG(1))
    end

    @testset "routed_network_infections rejects a route that proposes its own contacts" begin
        # a route for which `reach` proposes its own contacts has nothing for
        # `routed_network_infections` to read as a fixed adjacency list;
        # caught here with a clear message rather than left to fail inside
        # `_route_kernel` once the likelihood tries to call a `nothing` kernel.
        n = 10
        windows = [
            RouteWindow(
                :community; until = (:recovered,), kernel = nothing,
                reach = _EveryoneElse(0.5, n)
            ),
        ]
        m = ModelSpec(RoutedNetwork(windows; n = n); progression = _sir(8.0))
        state = simulate(m; n_initial = 2, rng = StableRNG(1))
        @test_throws ArgumentError routed_network_infections(state, m)
    end

    @testset "RoutedMassActionHazard reads only its own route's windows" begin
        # 1 is infectious on the household route over (0, 10] and on the
        # community route over (0, 1] only (say isolation closed it early); 2
        # is a secondary infected at t = 5, after 1's community window closed
        # but while the household one is still open. Mass action confined to
        # the community route must not count 1 any more, even though they are
        # still infectious on the household route.
        empty_contacts = [Int[], Int[]]
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = Exponential(1.0), reach = empty_contacts),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(1.0), reach = empty_contacts),
        ]
        data = RoutedNetworkInfections(
            [:household, :community], [empty_contacts, empty_contacts],
            [[0.0, NaN], [0.0, NaN]], [[10.0, Inf], [1.0, Inf]],
            [0.0, 5.0], [true, false]; community_end = 10.0
        )
        N = 5
        routed = RoutedMassActionHazard(
            :community, MassActionHazard(; transmission_rate = N, population_size = N)
        )
        # nobody is infectious on the community route at t = 5, so the
        # secondary has zero density under it
        @test pairwise_surv_loglik(windows, data; external_hazard = routed) == -Inf
    end

    @testset "a vaccination's change in susceptibility is evaluated structurally" begin
        hh, comm = _routed_adjacency(20, 4)
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = Exponential(3.0), reach = hh),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(10.0), reach = comm),
        ]
        ct = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), FlagOnly())
        process = RoutedNetwork(windows)
        clinical = clinical_presentation(incubation_period = Dirac(0.0))

        @testset "the structured likelihood matches an explicit vaccine effect" begin
            rv = RingVaccination(leaky_efficacy = 0.5)
            m = ModelSpec(
                process; progression = _sir(8.0), attributes = clinical,
                interventions = [ct, rv]
            )
            state = simulate(m; n_initial = 2, rng = StableRNG(5))
            data = routed_network_infections(state, m)
            @test any(!ismissing, data.host_times.immunity_time)

            explicit = pairwise_surv_loglik(
                windows, data; susceptibility = EpiBranch.vaccine_effect(rv)
            )
            @test loglikelihood(data, m) ≈ explicit

            unvaccinated = ModelSpec(
                process; progression = _sir(8.0), attributes = clinical,
                interventions = [ct]
            )
            @test loglikelihood(data, m) != loglikelihood(data, unvaccinated)
        end

        @testset "A response below 1 round-trips through the structured likelihood too" begin
            rv = RingVaccination(all_or_nothing_efficacy = 0.4, leaky_efficacy = 1.0)
            m = ModelSpec(
                process; progression = _sir(8.0), attributes = clinical,
                interventions = [ct, rv]
            )
            state = simulate(m; n_initial = 2, rng = StableRNG(6))
            data = routed_network_infections(state, m)
            explicit = pairwise_surv_loglik(
                windows, data; susceptibility = EpiBranch.vaccine_effect(rv)
            )
            @test loglikelihood(data, m) ≈ explicit
            @test isfinite(loglikelihood(data, m))
        end

        @testset "a single route matches NetworkProcess with the same vaccination" begin
            # A single-route `RoutedNetworkInfections` has exactly the columns
            # a `NetworkInfections` over the same adjacency does, so the two
            # likelihoods must agree on the same recorded outbreak and vaccine
            # effect, regardless of how each simulator arrived at it.
            adj = ring_adjacency(80)
            k = Exponential(2.0)
            rv = RingVaccination(leaky_efficacy = 0.5)
            routed_m = ModelSpec(
                RoutedNetwork([RouteWindow(:all; until = (:recovered,), kernel = k, reach = adj)]);
                progression = _sir(8.0), attributes = clinical, interventions = [ct, rv]
            )
            state = simulate(routed_m; n_initial = 2, rng = StableRNG(7))
            routed_data = routed_network_infections(state, routed_m)

            plain_m = ModelSpec(
                NetworkProcess(adj, k; until = (:recovered,));
                progression = _sir(8.0), attributes = clinical, interventions = [ct, rv]
            )
            plain_data = NetworkInfections(
                adj, routed_data.infection_time, routed_data.infectious_time[1],
                routed_data.removal_time[1], routed_data.is_index;
                community_end = routed_data.community_end, followup_end = routed_data.followup_end,
                host_times = routed_data.host_times
            )
            @test loglikelihood(routed_data, routed_m) ≈ loglikelihood(plain_data, plain_m)
        end

        @testset "a post-exposure effect is still refused" begin
            rv = RingVaccination(leaky_efficacy = 0.5, post_exposure_efficacy = 0.3)
            m = ModelSpec(
                process; progression = _sir(8.0), attributes = clinical,
                interventions = [ct, rv]
            )
            state = simulate(m; n_initial = 2, rng = StableRNG(8))
            data = routed_network_infections(state, m)
            @test_throws ArgumentError loglikelihood(data, m)
        end

        @testset "fitting protection on a simulated routed outbreak recovers it" begin
            true_efficacy = 0.6
            hh2, comm2 = _routed_adjacency(150, 4)
            windows2 = [
                RouteWindow(:household; until = (:recovered,), kernel = Exponential(3.0), reach = hh2),
                RouteWindow(:community; until = (:recovered,), kernel = Exponential(10.0), reach = comm2),
            ]
            rv = RingVaccination(leaky_efficacy = true_efficacy)
            m = ModelSpec(
                RoutedNetwork(windows2); progression = _sir(8.0), attributes = clinical,
                interventions = [ct, rv]
            )
            state = simulate(m; n_initial = 5, rng = StableRNG(9))
            data = routed_network_infections(state, m)
            @test any(!ismissing, data.host_times.immunity_time)

            logit(p) = log(p / (1 - p))
            invlogit(x) = 1 / (1 + exp(-x))
            g(x) = pairwise_surv_loglik(
                windows2, data;
                susceptibility = VaccineEffect(leaky_efficacy = invlogit(x))
            )
            θ = logit(true_efficacy)
            θhat, se = _newton_mle(g, θ)
            @test abs(θhat - θ) < 3 * se
        end

        @testset "a vaccinated host still gets a gated route and an external hazard" begin
            # A vaccinated host's mixture goes through `_routed_modifier_loglik`
            # for every route and the external hazard alike. A route gated to
            # removal by interventions and a non-zero `external_hazard` must both
            # reach the survival and event terms in that function, which an
            # unvaccinated host's plain sum goes through with no modifier.
            windows3 = [
                RouteWindow(:household; until = (:recovered,), kernel = Exponential(3.0), reach = hh),
                RouteWindow(
                    :community; until = (:recovered,),
                    kernel = Exponential(10.0), reach = comm
                ),
            ]
            iso = Isolation(
                delay = Exponential(1.5),
                test_sensitivity = 1.0, duration = 7.0
            )
            rv = RingVaccination(leaky_efficacy = 0.5)
            process3 = RoutedNetwork(windows3; introductions = IntroductionHazard(rate = 0.02, until = 20.0))
            m = ModelSpec(
                process3; progression = _sir(10.0), attributes = clinical,
                interventions = [ct, rv, iso]
            )
            state = simulate(m; n_initial = 5, rng = StableRNG(10))
            data = routed_network_infections(state, m)
            @test any(!ismissing, data.host_times.immunity_time)
            @test haskey(data.host_times, EpiBranch.REMOVAL_STRETCHES_KEY)

            explicit = pairwise_surv_loglik(
                windows3, data;
                susceptibility = EpiBranch.vaccine_effect(rv), external_hazard = 0.02
            )
            @test loglikelihood(data, m) ≈ explicit
            @test isfinite(loglikelihood(data, m))
        end
    end

    @testset "differentiable in the route kernels' parameters (ForwardDiff)" begin
        hh, comm = _routed_adjacency(30, 4)
        windows(θ) = [
            RouteWindow(:household; until = (:recovered,), kernel = Exponential(exp(θ[1])), reach = hh),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(exp(θ[2])), reach = comm),
        ]
        m = ModelSpec(RoutedNetwork(windows([log(3.0), log(10.0)])); progression = _sir(8.0))
        data = routed_network_infections(simulate(m; n_initial = 3, rng = StableRNG(6)), m)

        f(θ) = pairwise_surv_loglik(windows(θ), data)
        x = [log(3.0), log(10.0)]
        h = 1.0e-6
        fd = [(f(x + h * e) - f(x - h * e)) / 2h for e in ([1.0, 0.0], [0.0, 1.0])]
        @test ForwardDiff.gradient(f, x) ≈ fd rtol = 1.0e-5
    end

    @testset "still differentiable in the route kernels' parameters under a susceptibility effect" begin
        # A vaccinated host's term goes through `_routed_mixture_loglik`, whose
        # `T` must cover the route kernels' own parameter type as well as the
        # mixture's, or its `T(-Inf)`/`T(l)` conversions throw once `θ` is a
        # `Dual` from differentiating the kernels rather than the mixture.
        hh, comm = _routed_adjacency(30, 4)
        windows(θ) = [
            RouteWindow(:household; until = (:recovered,), kernel = Exponential(exp(θ[1])), reach = hh),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(exp(θ[2])), reach = comm),
        ]
        ct = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), FlagOnly())
        rv = RingVaccination(leaky_efficacy = 0.5)
        clinical = clinical_presentation(incubation_period = Dirac(0.0))
        m = ModelSpec(
            RoutedNetwork(windows([log(3.0), log(10.0)])); progression = _sir(8.0),
            attributes = clinical, interventions = [ct, rv]
        )
        state = simulate(m; n_initial = 3, rng = StableRNG(6))
        data = routed_network_infections(state, m)
        @test any(!ismissing, data.host_times.immunity_time)

        f(θ) = pairwise_surv_loglik(
            windows(θ), data; susceptibility = EpiBranch.vaccine_effect(rv)
        )
        x = [log(3.0), log(10.0)]
        h = 1.0e-6
        fd = [(f(x + h * e) - f(x - h * e)) / 2h for e in ([1.0, 0.0], [0.0, 1.0])]
        @test ForwardDiff.gradient(f, x) ≈ fd rtol = 1.0e-5
    end

    @testset "differentiable in the external hazard under a susceptibility effect" begin
        # A vaccinated host's term goes through `_routed_mixture_loglik`, whose
        # `T` must cover the parameter type of the external hazard as well as
        # that of the mixture, or its `T(-Inf)`/`T(l)` conversions throw once
        # the external hazard is a `Dual` from being differentiated.
        hh, comm = _routed_adjacency(30, 4)
        ws = [
            RouteWindow(:household; until = (:recovered,), kernel = Exponential(3.0), reach = hh),
            RouteWindow(
                :community; until = (:recovered,),
                kernel = Exponential(10.0), reach = comm
            ),
        ]
        ct = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), FlagOnly())
        clinical = clinical_presentation(incubation_period = Dirac(0.0))
        iso = Isolation(
            delay = Exponential(1.5),
            test_sensitivity = 1.0, duration = 7.0
        )
        rv = RingVaccination(leaky_efficacy = 0.5)
        m = ModelSpec(
            RoutedNetwork(ws; introductions = IntroductionHazard(rate = 0.02, until = 20.0));
            progression = _sir(10.0), attributes = clinical, interventions = [ct, rv, iso]
        )
        state = simulate(m; n_initial = 5, rng = StableRNG(10))
        data = routed_network_infections(state, m)
        @test any(!ismissing, data.host_times.immunity_time)

        f(θ) = pairwise_surv_loglik(
            ws, data;
            susceptibility = EpiBranch.vaccine_effect(rv), external_hazard = exp(θ[1])
        )
        x = [log(0.02)]
        @test isfinite(f(x))
        h = 1.0e-6
        fd = (f(x .+ h) - f(x .- h)) / 2h
        @test ForwardDiff.gradient(f, x) ≈ [fd] rtol = 1.0e-5
    end

    @testset "a structurally infeasible host has a zero gradient, not just -Inf" begin
        # host 1 infects host 2 on the only route, but closes before host 2's
        # infection time. Host 2's survival term then accumulates hazard
        # (depending on the kernel's rate) while its event term stays empty,
        # so the likelihood is -Inf at every parameter value. Its gradient
        # must be the zero vector, not whatever host 2's discarded survival
        # term would otherwise leave behind in the shared running total.
        reach = [[2], Int[]]
        data = RoutedNetworkInfections(
            [:community], [reach], [[0.0, 0.0]], [[2.0, Inf]],
            [0.0, 5.0], [true, false]
        )
        f(θ) = pairwise_surv_loglik(
            [RouteWindow(:community; until = (:recovered,), kernel = Exponential(exp(θ[1])), reach = reach)],
            data
        )
        @test f([0.0]) == -Inf
        @test ForwardDiff.gradient(f, [0.0]) == [0.0]
    end
    @testset "condition_on and layout keywords" begin
        hh, comm = _routed_adjacency(30, 4)
        windows = [
            RouteWindow(:household; until = (:recovered,), kernel = Weibull(1.5, 4.0), reach = hh),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(10.0), reach = comm),
        ]
        m = ModelSpec(RoutedNetwork(windows); progression = _sir(8.0))
        data = routed_network_infections(simulate(m; n_initial = 3, rng = StableRNG(2)), m)
        layout = compile_contact_pairs(data; condition_on = EarliestInfected())
        @test loglikelihood(data, m; condition_on = EarliestInfected()) ==
            pairwise_surv_loglik(windows, data, layout)
        @test loglikelihood(data, m; layout) == loglikelihood(data, m.process; layout)
    end
end
