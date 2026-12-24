# A user-defined risk reuses tracing state without implementing dose delivery.
struct _TraceProtection <: EpiBranch.AbstractIntervention end
function EpiBranch.competing_risk(::_TraceProtection, parent, contact, state)
    is_traced(contact) || return nothing
    return Risk(event_time = contact.state[:trace_time], block_probability = 1.0)
end

# Tests for NetworkProcess: a rate-based (contact-interval) network run
# on the shared continuous-time Sellke race.

# Moves one host record on every case, so a route whose kernel declares that
# record redraws its pending contacts at each step.
struct _TickHosts <: EpiBranch.AbstractIntervention end
function EpiBranch.resolve_individual!(::_TickHosts, ind, state)
    for person in individuals(state)
        person.state[:tick] = state.cumulative_cases
    end
    return nothing
end

# Sets one record on every host at the second case, which only the route
# declaring it should follow.
struct _FlagHosts <: EpiBranch.AbstractIntervention end
function EpiBranch.resolve_individual!(::_FlagHosts, ind, state)
    state.cumulative_cases == 2 || return nothing
    for person in individuals(state)
        person.state[:flag] = 1
    end
    return nothing
end

# Sets one individual's own `:mode` at the start, which only a route whose
# kernel declares it should follow.
struct _SetMode <: EpiBranch.AbstractIntervention
    id::Int
end
function EpiBranch.initialise_individual!(n::_SetMode, individual, state)
    individual.id == n.id && (individual.state[:mode] = 1)
    return nothing
end

# Number of infected nodes in a finished simulation.
n_infected(state) = count(is_infected, individuals(state))

# A per-contact risk written from outside the package, blocking every
# transmission it is asked about.
struct BlockEverything <: EpiBranch.AbstractIntervention end
function EpiBranch.competing_risk(::BlockEverything, parent, contact, state)
    return Risk(block_probability = 1.0)
end

# A trace action that counts how many times each contact is traced, so a test
# can catch a contact being traced more than once.
mutable struct _CountingAction <: EpiBranch.TraceAction
    counts::Dict{Int, Int}
end
_CountingAction() = _CountingAction(Dict{Int, Int}())
function EpiBranch.apply_trace!(a::_CountingAction, contact, state, trace_time, rng)
    a.counts[contact.id] = get(a.counts, contact.id, 0) + 1
    contact.state[:traced] = true
    contact.state[:quarantined] = true
    return nothing
end

struct LazyAdjacency <: AbstractVector{Vector{Int32}}
    stored::Vector{Vector{Int}}
    reads::Vector{Int}
end
Base.size(a::LazyAdjacency) = size(a.stored)
function Base.getindex(a::LazyAdjacency, i::Int)
    push!(a.reads, i)
    return Int32.(a.stored[i])
end

# Neighbours as `Int32` in one array with an offset per person, indexing to a view.
struct FlatAdjacency <: AbstractVector{SubArray{Int32, 1, Vector{Int32}, Tuple{UnitRange{Int}}, true}}
    neighbours::Vector{Int32}
    offsets::Vector{Int}
end
Base.size(a::FlatAdjacency) = (length(a.offsets) - 1,)
Base.getindex(a::FlatAdjacency, i::Int) = view(a.neighbours, (a.offsets[i] + 1):a.offsets[i + 1])

@testset "NetworkProcess" begin
    @testset "construction" begin
        ring = ring_adjacency(5)
        m = NetworkProcess(ring, Exponential(2.0))
        @test m isa NetworkProcess
        @test length(m.adjacency) == 5
        @test m.adjacency[1] == [5, 2]
        @test m.window.from === nothing              # window start derived from the progression

        # a Vector{Vector{Int}} is kept as given rather than copied
        @test m.adjacency === ring

        ring32 = [Int32.(nbrs) for nbrs in ring]
        m32 = NetworkProcess(ring32, Exponential(2.0))
        @test m32.adjacency === ring32

        flat = FlatAdjacency(Int32.(reduce(vcat, ring)), Int[0; cumsum(length.(ring))])
        mflat = NetworkProcess(flat, Exponential(2.0))
        @test mflat.adjacency === flat
        @test EpiBranch.host_count(mflat) == 5
        rec = [Transition(:recovered; from = :infection, delay = 3.0, terminal = true)]
        sim(p) = simulate(
            ModelSpec(p; progression = rec); initial_cases = [1], rng = StableRNG(7)
        )
        times(s) = [i.infection_time for i in s.individuals]
        @test times(sim(mflat)) == times(sim(m))
        d_flat = network_infections(sim(mflat), mflat)
        d_list = network_infections(sim(m), m)
        @test d_flat.contacts === flat
        @test loglikelihood(d_flat, mflat) == loglikelihood(d_list, m)
        @test isempty(introductions(m))
        @test EpiBranch.population_size(m) isa EpiBranch.NoPopulation

        # with no latent transition the window opens at :infection
        @test EpiBranch.infectious_from(_sir(6.0)) === :infection

        # a latent transition anchors the window at :infectious
        seir = [
            Transition(:infectious; from = :infection, delay = LogNormal(1.0, 0.4)),
            Transition(
                :recovered; from = :infectious, delay = Gamma(6, 1),
                terminal = true
            ),
        ]
        @test EpiBranch.infectious_from(seir) === :infectious

        # a scalar and a distribution external hazard are both accepted
        @test NetworkProcess(ring, Exponential(2.0); introductions = IntroductionHazard(rate = 0.05)) isa
            NetworkProcess
        @test NetworkProcess(ring, Exponential(2.0); introductions = IntroductionHazard(rate = Exponential(20.0))) isa
            NetworkProcess
        @test_throws ArgumentError NetworkProcess(
            ring, Exponential(2.0);
            introductions = IntroductionHazard(rate = -1.0)
        )

        # so is a vector with one entry per node, or a function of a node's
        # number, for a community hazard that differs between them
        @test NetworkProcess(
            ring, Exponential(2.0); introductions = IntroductionHazard(rate = fill(0.05, 5))
        ) isa NetworkProcess
        @test NetworkProcess(
            ring, Exponential(2.0); introductions = IntroductionHazard(rate = j -> j <= 2 ? 0.05 : 0.01)
        ) isa NetworkProcess
        @test_throws ArgumentError NetworkProcess(
            ring, Exponential(2.0); introductions = IntroductionHazard(rate = [0.05, -0.01, 0.0, 0.0, 0.0])
        )
        @test_throws DimensionMismatch NetworkProcess(
            ring, Exponential(2.0); introductions = IntroductionHazard(rate = fill(0.05, 4))
        )

        # a matrix builds the same ring structure
        A = zeros(5, 5)
        for i in 1:5
            A[i, mod1(i + 1, 5)] = 1.0
            A[mod1(i + 1, 5), i] = 1.0
        end
        mA = NetworkProcess(A, Exponential(2.0))
        @test Set(Set.(mA.adjacency)) == Set(Set.(ring))

        # a per-edge kernel must line up with the adjacency list
        edge_k = [[Exponential(2.0) for _ in nbrs] for nbrs in ring]
        @test NetworkProcess(ring, edge_k) isa NetworkProcess
        bad = [[Exponential(2.0)] for _ in ring]   # wrong per-node lengths
        @test_throws ArgumentError NetworkProcess(ring, bad)

        @test_throws ArgumentError NetworkProcess(ring, "Geometric")
        @test_throws ArgumentError NetworkProcess(ring, 3.0)
        let star = vcat([collect(2:5)], [[1] for _ in 2:5]),
                rec = [Transition(:recovered; from = :infection, delay = 3.0, terminal = true)],
                n_infected(s) = count(i -> isfinite(i.infection_time), s.individuals)

            direct = simulate(
                ModelSpec(NetworkProcess(star, Geometric(0.3)); progression = rec);
                initial_cases = [1], rng = StableRNG(1)
            )
            wrapped = simulate(
                ModelSpec(NetworkProcess(star, (i, j) -> Geometric(0.3)); progression = rec);
                initial_cases = [1], rng = StableRNG(1)
            )
            @test n_infected(direct) == n_infected(wrapped)

            # a calendar folds around a discrete kernel as around a continuous one
            sched = Steps([3.0], [1.0, 0.5])
            @test NetworkProcess(star, Geometric(0.3); calendar = sched) isa NetworkProcess
            @test NetworkProcess(star, Exponential(2.0); calendar = sched) isa NetworkProcess
            @test all(
                i -> !isfinite(i.infection_time) || isinteger(i.infection_time),
                direct.individuals
            )

            # a discrete kernel can be simulated, also folded around a calendar, but the likelihood refuses a bare one
            folded = simulate(
                ModelSpec(NetworkProcess(star, Geometric(0.3); calendar = sched); progression = rec);
                initial_cases = [1], rng = StableRNG(1)
            )
            @test n_infected(folded) >= 1
            @test all(i -> !isfinite(i.infection_time) || i.infection_time >= 0, folded.individuals)
            @test_throws ArgumentError loglikelihood(
                network_infections(direct, NetworkProcess(star, Geometric(0.3))),
                NetworkProcess(star, Geometric(0.3))
            )
        end

        # community_end must be non-negative (Inf allowed); negative and NaN are rejected
        @test NetworkProcess(ring, Exponential(2.0); introductions = IntroductionHazard(rate = 0.0, until = Inf)) isa NetworkProcess
        @test NetworkProcess(ring, Exponential(2.0); introductions = IntroductionHazard(rate = 0.0, until = 0.0)) isa NetworkProcess
        @test_throws ArgumentError NetworkProcess(ring, Exponential(2.0); introductions = IntroductionHazard(rate = 0.0, until = -1.0))
        @test_throws ArgumentError NetworkProcess(ring, Exponential(2.0); introductions = IntroductionHazard(rate = 0.0, until = NaN))

    end

    @testset "moderate contact rate spreads to some of a ring" begin
        n = 30
        m = ModelSpec(
            NetworkProcess(ring_adjacency(n), Exponential(2.0));
            progression = _sir(5.0)
        )
        state = simulate(m; rng = StableRNG(1))
        k = n_infected(state)
        @test 1 < k <= n                        # spread beyond the index, bounded by the graph
    end

    @testset "contacts of a lazy network are read only for people it reaches" begin
        n = 60
        ring = ring_adjacency(n)
        reads = Int[]
        lazy = LazyAdjacency(ring, reads)
        mk(adj) = ModelSpec(
            NetworkProcess(adj, Exponential(2.0)); progression = _sir(5.0)
        )
        proc = NetworkProcess(lazy, Exponential(2.0))
        @test proc.adjacency === lazy
        @test isempty(reads)                    # construction reads nothing
        @test sprint(show, proc) isa String
        @test isempty(reads)                    # nor does printing

        s_lazy = simulate(mk(lazy); rng = StableRNG(3))
        s_stored = simulate(mk(ring); rng = StableRNG(3))
        @test isequal(
            [i.infection_time for i in individuals(s_lazy)],
            [i.infection_time for i in individuals(s_stored)]
        )
        @test n_infected(s_lazy) > 1
        @test !isempty(reads)

        # a short outbreak touches few people's contacts
        empty!(reads)
        simulate(mk(lazy); n_initial = 1, max_time = 0.0, rng = StableRNG(3))
        @test length(unique(reads)) <= 2
    end

    @testset "a callable kernel does not read a lazy network again" begin
        n = 60
        ring = ring_adjacency(n)
        reads = Int[]
        lazy = LazyAdjacency(ring, reads)
        kern(i, j) = Exponential(2.0)
        mk(adj) = ModelSpec(NetworkProcess(adj, kern); progression = _sir(5.0))
        s_lazy = simulate(mk(lazy); rng = StableRNG(3))
        s_stored = simulate(mk(ring); rng = StableRNG(3))
        @test isequal(
            [i.infection_time for i in individuals(s_lazy)],
            [i.infection_time for i in individuals(s_stored)]
        )
        # one read of each infectious person's contacts, none per neighbour
        n_inf = count(i -> isfinite(i.infection_time), individuals(s_lazy))
        @test length(reads) <= 2 * n_inf
    end

    @testset "n_initial larger than the population is refused" begin
        m = ModelSpec(
            NetworkProcess(ring_adjacency(10), Exponential(2.0));
            progression = _sir(5.0)
        )
        @test_throws ArgumentError simulate(m; n_initial = 11, rng = StableRNG(1))
        state = simulate(m; n_initial = 10, max_time = 0.0, rng = StableRNG(1))
        @test n_infected(state) == 10
    end

    @testset "very short contact interval infects the whole connected graph" begin
        n = 40
        # contact intervals (mean 0.05) almost always fall within a long
        # infectious period (20), so every edge transmits: the whole ring.
        m = ModelSpec(
            NetworkProcess(ring_adjacency(n), Exponential(0.05));
            progression = _sir(20.0)
        )
        state = simulate(m; rng = StableRNG(2))
        @test n_infected(state) == n
    end

    @testset "isolation cuts transmission" begin
        # A rate-based network lets a *shortened infectious window* curtail
        # onward transmission — the thing a coin-flip-per-edge model cannot
        # express. Same graph, same fast kernel; isolating each case at 0.3
        # (well before the 20-unit recovery) closes its window early.
        n = 60
        ring = ring_adjacency(n)
        kernel = Exponential(0.5)

        baseline = ModelSpec(
            NetworkProcess(ring, kernel);
            progression = [
                Transition(
                    :recovered; from = :infection,
                    delay = (rng, ind) -> 20.0, terminal = true
                ),
            ]
        )
        isolating = ModelSpec(
            NetworkProcess(ring, kernel);
            progression = [
                Transition(
                    :recovered; from = :infection,
                    delay = (rng, ind) -> 20.0, terminal = true
                ),
                Transition(
                    :isolated; from = :infection,
                    delay = (rng, ind) -> 0.3
                ),
            ]
        )   # :isolated ∈ until closes the window

        k_base = n_infected(simulate(baseline; rng = StableRNG(3)))
        k_iso = n_infected(simulate(isolating; rng = StableRNG(3)))
        @test k_base == n                          # unimpeded: the whole ring
        @test k_iso < k_base                        # isolation curtails the outbreak
    end

    @testset "Isolation intervention curtails the outbreak" begin
        # The Isolation *intervention* (not a Transition) now runs on the
        # continuous-time network path: its resolve_individual! runs in the
        # Sellke race and its isolation time closes the infectious window.
        n = 60
        ring = ring_adjacency(n)
        kernel = Exponential(0.5)
        prog = [
            Transition(:onset; from = :infection, delay = 0.1),
            Transition(
                :recovered; from = :infection,
                delay = (rng, ind) -> 20.0, terminal = true
            ),
        ]

        baseline = ModelSpec(NetworkProcess(ring, kernel); progression = prog)
        isolating = ModelSpec(
            NetworkProcess(ring, kernel); progression = prog,
            interventions = [Isolation(delay = Exponential(0.2), duration = Inf)]
        )

        @test n_infected(simulate(isolating; rng = StableRNG(3))) <
            n_infected(simulate(baseline; rng = StableRNG(3)))
    end

    @testset "per-individual susceptibility and infectiousness apply" begin
        # Both multipliers thin the edge's hazard, folded into the
        # contact-interval draw as `S(t)^m`, rather than blocking each contact
        # with probability `1 - m`.
        n = 300
        ring = ring_adjacency(n, 2)
        build(attrs) = ModelSpec(
            NetworkProcess(ring, Exponential(1.5));
            progression = _sir(Exponential(4.0)), attributes = attrs
        )
        meansize(attrs) = sum(
            simulate(build(attrs); rng = StableRNG(s), n_initial = 3).cumulative_cases
                for s in 1:10
        ) / 10

        full = meansize(transmission_traits(susceptibility = 1.0))
        half = meansize(transmission_traits(susceptibility = 0.5))
        @test half < full
        @test meansize(transmission_traits(susceptibility = 0.2)) < half

        # Susceptibility 0 blocks every proposal, so only the seeds are infected.
        blocked = simulate(
            build(transmission_traits(susceptibility = 0.0));
            rng = StableRNG(1), n_initial = 3
        )
        @test blocked.cumulative_cases == 3

        @test meansize(transmission_traits(infectiousness = 0.5)) < full
        silent = simulate(
            build(transmission_traits(infectiousness = 0.0));
            rng = StableRNG(1), n_initial = 3
        )
        @test silent.cumulative_cases == 3
    end

    @testset "lazy population" begin
        # A node the outbreak never reaches costs nothing beyond its slot in
        # `individuals`: no attribute draw, no intervention setup.
        n = 2000
        calls = Ref(0)
        build() = ModelSpec(
            NetworkProcess(ring_adjacency(n, 2), Exponential(1.5));
            progression = _sir(Exponential(4.0)), attributes = (rng, ind) -> (calls[] += 1)
        )
        calls[] = 0
        lazy = simulate(build(); rng = StableRNG(1), n_initial = 1)
        @test calls[] < n_infected(lazy) * 10   # a handful of neighbours per case, not the network
        @test calls[] > 0

        # A node never reached reads as never infected, untouched by any
        # intervention, at the neutral susceptibility and infectiousness.
        untouched = findfirst(ind -> !is_infected(ind) && ind.id == 0, individuals(lazy))
        @test untouched !== nothing
        placeholder = individuals(lazy)[untouched]
        @test placeholder.susceptibility == 1 && placeholder.infectiousness == 1
        @test isempty(placeholder.state) || collect(keys(placeholder.state)) == [:infected]

        # `realise!` draws for the nodes the run did not create.
        reached = calls[]
        EpiBranch.realise!(lazy)
        @test calls[] == n
        @test reached > 0

        # Under common random numbers, a node draws the same attributes
        # whichever order the nodes were created in, so `realise!` after a run
        # gives the draws of a population created in order.
        crn_build() = ModelSpec(
            NetworkProcess(ring_adjacency(n, 2), Exponential(1.5));
            progression = _sir(Exponential(4.0)),
            attributes = transmission_traits(susceptibility = Beta(2, 5))
        )
        first_run = simulate(crn_build(); rng = CommonRandomNumbers(7), n_initial = 1)
        second_run = simulate(crn_build(); rng = CommonRandomNumbers(7), n_initial = 1)
        EpiBranch.realise!(first_run)
        EpiBranch.realise!(second_run)
        @test getfield.(individuals(first_run), :susceptibility) ==
            getfield.(individuals(second_run), :susceptibility)
        @test all(i -> individuals(first_run)[i].id == i, eachindex(individuals(first_run)))
    end

    @testset "a risk reads another case's trace before exposure" begin
        # A different case can trace a node after its infector has settled but
        # before exposure. Resolve the risk at exposure time so it sees that trace.
        clinical = clinical_presentation(
            incubation_period = LogNormal(0.0, 0.3),
            prob_asymptomatic = 0.4
        )
        ivs = [
            Isolation(
                delay = Exponential(0.5), test_sensitivity = 1.0,
                post_isolation_transmission = 1.0, duration = Inf
            ),
            ContactTracing(
                probability = 0.7, delay = Exponential(0.2),
                action = FlagOnly()
            ),
            _TraceProtection(),
        ]
        model = ModelSpec(
            NetworkProcess(ring_adjacency(400, 3), Exponential(3.0));
            progression = _sir(Exponential(6.0)), interventions = ivs,
            attributes = clinical
        )
        traced_at_infection(ind) = is_traced(ind) && ind.parent_id != 0 &&
            ind.state[:trace_time] <= ind.infection_time
        runs = [simulate(model; rng = StableRNG(s), n_initial = 3) for s in 1:15]
        @test any(st -> count(is_traced, individuals(st)) > 0, runs)
        @test !any(st -> any(traced_at_infection, individuals(st)), runs)
    end

    @testset "onset is measured from each case's own infection time" begin
        # Nodes are created, and their incubation periods drawn, before the
        # race sets their infection times. Isolation depends on onset, so onset
        # must be counted from the time each case was infected.
        clinical = clinical_presentation(incubation_period = LogNormal(1.0, 0.3))
        iso = Isolation(
            delay = Exponential(1.0),
            test_sensitivity = 1.0, duration = Inf
        )
        m = ModelSpec(
            NetworkProcess(ring_adjacency(200), Exponential(2.0));
            progression = _sir(10.0), attributes = clinical, interventions = [iso]
        )
        state = simulate(m; n_initial = 1, rng = StableRNG(3))
        secondary = [
            ind
                for ind in individuals(state)
                if is_infected(ind) && ind.parent_id != 0
        ]
        @test !isempty(secondary)
        @test all(onset_time(ind) >= ind.infection_time for ind in secondary)
        @test all(
            onset_time(ind) - ind.infection_time ≈ ind.state[:incubation_period]
                for ind in secondary
        )
        @test all(isolation_time(ind) >= onset_time(ind) for ind in secondary)

        # Tracing that flags contacts without quarantining them isolates a
        # traced contact no earlier than its own onset, which is only known once
        # the race has infected it.
        flag = ContactTracing(
            probability = 1.0,
            delay = Exponential(0.5), action = FlagOnly()
        )
        traced_model = ModelSpec(
            NetworkProcess(ring_adjacency(300), Exponential(2.0));
            progression = _sir(10.0), attributes = clinical, interventions = [iso, flag]
        )
        traced = [
            ind
                for s in 1:20
                for ind in simulate(traced_model; n_initial = 1, rng = StableRNG(s)).individuals
                if is_infected(ind) && is_traced(ind) && isfinite(isolation_time(ind))
        ]
        @test !isempty(traced)
        @test all(isolation_time(ind) >= onset_time(ind) for ind in traced)

        # With no test-positive cases, only the traced pathway can isolate. A
        # contact is traced before the race has settled its onset, so this
        # checks that the trace is still recorded and turned into isolation.
        no_test = Isolation(
            delay = Exponential(1.0),
            test_sensitivity = 0.0, duration = Inf
        )
        flag_only = ContactTracing(OnSymptomOnset(), 1.0, Exponential(0.5), FlagOnly())
        untested = ModelSpec(
            NetworkProcess(ring_adjacency(300), Exponential(2.0));
            progression = _sir(10.0), attributes = clinical,
            interventions = [no_test, flag_only]
        )
        isolated = [
            ind
                for s in 1:20
                for ind in simulate(untested; n_initial = 1, rng = StableRNG(s)).individuals
                if is_infected(ind) && isfinite(isolation_time(ind))
        ]
        @test !isempty(isolated)
        @test all(is_traced, isolated)
        @test all(isolation_time(ind) >= onset_time(ind) for ind in isolated)

        routed = ModelSpec(
            RoutedNetwork(
                [
                    RouteWindow(
                        :contact; until = (:recovered,),
                        kernel = Exponential(2.0), reach = ring_adjacency(200)
                    ),
                ]
            );
            progression = _sir(10.0), attributes = clinical
        )
        state = simulate(routed; n_initial = 1, rng = StableRNG(3))
        secondary = [
            ind
                for ind in individuals(state)
                if is_infected(ind) && ind.parent_id != 0
        ]
        @test !isempty(secondary)
        @test all(
            onset_time(ind) - ind.infection_time ≈ ind.state[:incubation_period]
                for ind in secondary
        )
    end

    @testset "state carries Float64 timing and renders a line list" begin
        m = ModelSpec(
            NetworkProcess(ring_adjacency(20), Exponential(1.0));
            progression = [
                Transition(:infectious; from = :infection, delay = LogNormal(1.0, 0.3)),
                Transition(:recovered; from = :infectious, delay = 6.0, terminal = true),
            ]
        )
        state = simulate(m; rng = StableRNG(4))
        @test state isa SimulationState{Float64}
        df = linelist(state)
        @test size(df, 1) == n_infected(state)          # one row per infected case
        @test :date_infectious in propertynames(df)     # the latent-period transition
        @test :date_recovered in propertynames(df)      # the removal transition
    end

    @testset "contacts() lists every infector-infectee pair the race settled" begin
        m = ModelSpec(NetworkProcess(ring_adjacency(20), Exponential(1.0)))
        state = simulate(m; rng = StableRNG(4))
        df = contacts(state)
        @test size(df, 1) == count(!=(0), linelist(state).parent_id)
        @test all(df.infected)
        expected = Set((ind.parent_id, ind.id) for ind in individuals(state) if ind.parent_id != 0)
        @test Set(zip(df.from, df.to)) == expected
    end

    @testset "external force of infection introduces community cases" begin
        n = 50
        m = ModelSpec(
            NetworkProcess(
                ring_adjacency(n), Exponential(2.0);
                introductions = IntroductionHazard(rate = 0.05, until = 30.0)
            );
            progression = _sir(6.0)
        )
        state = simulate(m; rng = StableRNG(5))
        df = linelist(state)
        @test count(df.index) >= 1                       # community introductions happened
        @test size(df, 1) > count(df.index)              # plus onward spread on the graph
    end

    @testset "risks reach community introductions" begin
        # An introduction comes from outside the population, and is put to the
        # same risks as a contact from a neighbour: the person's susceptibility
        # scales the community hazard, and an intervention's block stops the
        # introduction it is in force for.
        n = 200
        infected(state) = count(is_infected, individuals(state))
        function community(ext, susceptibility, ivs = AbstractIntervention[])
            m = ModelSpec(
                # a contact interval far beyond the window leaves only
                # community introductions
                NetworkProcess(
                    ring_adjacency(n), Exponential(1.0e6);
                    introductions = IntroductionHazard(rate = ext, until = 30.0)
                );
                progression = _sir(6.0), interventions = ivs,
                attributes = transmission_traits(; susceptibility)
            )
            return infected(simulate(m; rng = StableRNG(5)))
        end
        for ext in (0.05, Exponential(20.0))
            @test community(ext, 0.0) == 0
            @test 0 < community(ext, 0.2) < community(ext, 1.0)
            # A user's own risk blocking everything blocks them too.
            @test community(ext, 1.0, [BlockEverything()]) == 0
        end

        # An introduction's source is outside the population, so a risk that
        # stands in for removing an infector does not reach it: isolating a
        # person, or quarantining them on being traced, is no protection from
        # acquiring an infection from the community.
        clinical = clinical_presentation(
            incubation_period = LogNormal(0.0, 0.3),
            prob_asymptomatic = 0.0
        )
        function introductions(ivs)
            m = ModelSpec(
                NetworkProcess(
                    ring_adjacency(n), Exponential(1.0e6);
                    introductions = IntroductionHazard(rate = 0.05, until = 30.0)
                );
                progression = _sir(6.0), interventions = ivs, attributes = clinical
            )
            return sum(infected(simulate(m; rng = StableRNG(s))) for s in 1:5) / 5
        end
        ct = ContactTracing(
            probability = 1.0, delay = Exponential(0.5),
            action = Quarantine(duration = Inf)
        )
        plain = introductions(AbstractIntervention[])
        for residual in (0.0, 0.5)
            iso = Isolation(
                delay = Exponential(1.0),
                test_sensitivity = 1.0, post_isolation_transmission = residual, duration = Inf
            )
            @test isapprox(introductions([iso, ct]), plain; rtol = 0.05)
        end
    end

    @testset "a fixed seed reproduces a pinned outbreak" begin
        # The race draws from the RNG stream in settling order, so these tests pin
        # that order, including ties. Several index cases share time 0, and a
        # deterministic kernel makes most candidate times coincide. Equal times
        # settle in member order.
        ring = ring_adjacency(10)
        st = simulate(
            ModelSpec(NetworkProcess(ring, Exponential(1.0)); progression = _sir(3.0));
            n_initial = 3, rng = StableRNG(42)
        )
        @test [ind.infection_time for ind in individuals(st)] ≈
            [
            0.0, 0.0, 1.8632965762164932, 2.5782092887560135,
            3.3022099197582895, 2.863219918235518, 2.2630946178202174, 1.6434086527718497,
            0.0, 0.9130775154945243,
        ]
        @test [ind.parent_id for ind in individuals(st)] == [0, 0, 2, 3, 6, 7, 8, 9, 0, 1]

        st = simulate(
            ModelSpec(NetworkProcess(ring, (i, j) -> Dirac(1.0)); progression = _sir(3.0));
            n_initial = 3, rng = StableRNG(42)
        )
        @test [ind.infection_time for ind in individuals(st)] ≈
            [0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 2.0, 1.0, 0.0, 1.0]
        @test [ind.parent_id for ind in individuals(st)] == [0, 0, 2, 3, 4, 7, 8, 9, 0, 1]
    end

    @testset "seeding multiple index nodes" begin
        n = 40
        m = ModelSpec(
            NetworkProcess(ring_adjacency(n), Exponential(50.0));
            progression = _sir(0.001)
        )                    # kernel far out of the window
        state = simulate(m; rng = StableRNG(6), n_initial = 4)
        df = linelist(state)
        @test count(df.index) == 4                        # four distinct seeds, no spread
        @test n_infected(state) == 4
    end

    @testset "per-edge and callable kernels spread on the graph" begin
        n = 30
        ring = ring_adjacency(n)
        # a per-edge kernel: one fast contact-interval distribution per listed edge
        edge_k = [[Exponential(0.05) for _ in nbrs] for nbrs in ring]
        state = simulate(
            ModelSpec(NetworkProcess(ring, edge_k); progression = _sir(20.0));
            rng = StableRNG(11)
        )
        @test n_infected(state) == n                      # every edge transmits: whole ring

        # a callable kernel: (infector, susceptible) -> Distribution, for covariates
        callable = (i, j) -> Exponential(0.05)
        state2 = simulate(
            ModelSpec(NetworkProcess(ring, callable); progression = _sir(20.0));
            rng = StableRNG(12)
        )
        @test n_infected(state2) == n
    end

    @testset "calendar-time external hazard introduces community cases" begin
        n = 40
        # a distribution external hazard (introduction times), not a constant rate
        m = ModelSpec(
            NetworkProcess(
                ring_adjacency(n), Exponential(2.0);
                introductions = IntroductionHazard(rate = Uniform(0.0, 20.0), until = 25.0)
            );
            progression = _sir(6.0)
        )
        df = linelist(simulate(m; rng = StableRNG(13)))
        @test count(df.index) >= 1

        # an external hazard with the default (infinite) community_end is rejected:
        # over an unbounded window it would seed every node
        @test_throws ArgumentError simulate(
            ModelSpec(
                NetworkProcess(ring_adjacency(n), Exponential(2.0); introductions = IntroductionHazard(rate = 0.05));
                progression = _sir(6.0)
            );
            rng = StableRNG(14)
        )
    end

    @testset "show and invalid external hazard" begin
        ring = ring_adjacency(5)
        # show, with and without an active external hazard
        @test occursin("NetworkProcess", repr(NetworkProcess(ring, Exponential(2.0))))
        @test occursin(
            "IntroductionHazard",
            repr(NetworkProcess(ring, Exponential(2.0); introductions = IntroductionHazard(rate = 0.05)))
        )
        # an external hazard that is neither a number nor a distribution is rejected
        @test_throws ArgumentError NetworkProcess(
            ring, Exponential(2.0);
            introductions = IntroductionHazard(rate = "not a hazard")
        )
    end

    @testset "conditioned simulation" begin
        # `condition` retries until the outbreak size falls in the range
        m = ModelSpec(
            NetworkProcess(ring_adjacency(40), Exponential(0.5));
            progression = _sir(20.0)
        )
        state = simulate(m; condition = 5:40, n_initial = 1, rng = StableRNG(1))
        @test state.cumulative_cases in 5:40
    end

    @testset "RoutedNetwork: per-route censoring" begin
        # Two routes over the same 120 people: households of 4 as cliques, and a
        # ring of community contacts. The only difference between the scenarios
        # is which routes isolation is allowed to cut.
        nh, hs = 30, 4
        n = nh * hs
        hh = [Int[] for _ in 1:n]
        for h in 0:(nh - 1), i in (h * hs + 1):(h * hs + hs),
                j in (h * hs + 1):(h * hs + hs)
            i != j && push!(hh[i], j)
        end
        comm = ring_adjacency(n)

        clinical = clinical_presentation(
            incubation_period = LogNormal(1.0, 0.3),
            prob_asymptomatic = 0.0
        )
        iso = Isolation(
            delay = Exponential(2.0),
            test_sensitivity = 1.0, duration = Inf
        )
        hk, ck = Weibull(1.5, 4.0), Exponential(20.0)

        at_home = OnRoutes(iso, (:community,))
        routes() = [
            RouteWindow(
                :household; until = (:recovered,),
                kernel = hk, reach = hh
            ),
            RouteWindow(
                :community; until = (:recovered,), kernel = ck,
                reach = comm
            ),
        ]

        run(ws, ivs) = sum(
            simulate(
                ModelSpec(
                    RoutedNetwork(ws);
                    progression = _sir(10.0), interventions = ivs,
                    attributes = clinical
                );
                n_initial = 2, rng = StableRNG(s)
            ).cumulative_cases
                for s in 1:40
        ) / 40

        removed = run(routes(), [iso])   # isolation cuts both
        selfiso = run(routes(), [at_home])       # household route survives

        # Self-isolation must be strictly worse than being removed outright:
        # the household route keeps running either way it is cut.
        @test selfiso > removed

        # Both must beat no control at all.
        @test removed < run(routes(), AbstractIntervention[])

        # Under self-isolation the surviving transmission is mostly within
        # households, which is the whole point of separating the routes.
        st = simulate(
            ModelSpec(
                RoutedNetwork(routes());
                progression = _sir(10.0), interventions = [at_home],
                attributes = clinical
            );
            n_initial = 2,
            rng = StableRNG(3)
        )
        hh_of(i) = (i - 1) ÷ hs
        pairs = [
            (ind.id, ind.parent_id)
                for ind in individuals(st)
                if is_infected(ind) && ind.parent_id != 0
        ]
        @test !isempty(pairs)
        @test count(p -> hh_of(p[1]) == hh_of(p[2]), pairs) > length(pairs) ÷ 2
    end

    @testset "RoutedNetwork: infection route recorded on the case" begin
        # Households of 4 as cliques, plus a community ring over the same
        # people, plus a community-wide external hazard: every route a case
        # can be infected through, seen from the case's own state.
        nh, hs = 20, 4
        n = nh * hs
        hh = [Int[] for _ in 1:n]
        for h in 0:(nh - 1), i in (h * hs + 1):(h * hs + hs),
                j in (h * hs + 1):(h * hs + hs)
            i != j && push!(hh[i], j)
        end
        comm = ring_adjacency(n)
        routes = [
            RouteWindow(:household; until = (:recovered,), kernel = Weibull(1.5, 4.0), reach = hh),
            RouteWindow(:community; until = (:recovered,), kernel = Exponential(20.0), reach = comm),
        ]

        # With no external hazard, a seed is a true index case rather than a
        # community introduction, and carries no route at all.
        no_hazard = simulate(
            ModelSpec(RoutedNetwork(routes); progression = _sir(10.0));
            n_initial = 2, rng = StableRNG(7)
        )
        index_df = linelist(no_hazard)
        @test all(ismissing, index_df.infection_route[index_df.index])

        m = ModelSpec(
            RoutedNetwork(routes; introductions = IntroductionHazard(rate = 0.02, until = 30.0));
            progression = _sir(10.0)
        )
        state = simulate(m; n_initial = 2, rng = StableRNG(7))
        df = linelist(state)

        @test :infection_route in propertynames(df)
        @test Set(skipmissing(df.infection_route)) ⊆ Set(["household", "community", "external"])
        @test "household" in df.infection_route
        @test "community" in df.infection_route
        @test "external" in df.infection_route

        # A case's recorded route matches the route its infector actually
        # reached it on: a household neighbour's route is :household, and vice
        # versa.
        by_id = Dict(ind.id => ind for ind in individuals(state))
        for ind in individuals(state)
            is_infected(ind) && ind.parent_id != 0 || continue
            infector = by_id[ind.parent_id]
            route = ind.state[:infection_route]
            if route == :household
                @test ind.id in hh[infector.id]
            elseif route == :community
                @test ind.id in comm[infector.id]
            end
        end

        # With the external hazard active, every seed is a community
        # introduction rather than a true index case, so all of them are
        # `:external` too.
        @test all(==("external"), df.infection_route[df.index])
    end

    @testset "NetworkProcess: introductions marked external, no route otherwise" begin
        # A plain NetworkProcess has one implicit route, not a named one, so
        # onward transmission along the graph carries no `:infection_route`;
        # only introductions from outside the population are distinguishable,
        # and those are `:external`.
        n = 50
        m = ModelSpec(
            NetworkProcess(
                ring_adjacency(n), Exponential(2.0);
                introductions = IntroductionHazard(rate = 0.05, until = 30.0)
            );
            progression = _sir(6.0)
        )
        state = simulate(m; rng = StableRNG(5))
        df = linelist(state)
        @test count(df.index) >= 1                        # community introductions happened
        @test :infection_route in propertynames(df)
        @test all(==("external"), df.infection_route[df.index])
        @test all(
            !haskey(ind.state, :infection_route)
                for ind in individuals(state) if is_infected(ind) && !ind.state[:index]
        )
    end

    @testset "RoutedNetwork: route start under a latent period" begin
        # Two nodes, a fixed 5-day latent period and near-immediate contact. A
        # route left at the default opens when the case becomes infectious; an
        # explicit `from = :infection` opens at infection.
        seir = [
            Transition(:infectious; from = :infection, delay = 5.0),
            Transition(:recovered; from = :infection, delay = 20.0, terminal = true),
        ]
        contact_time(from) = begin
            w = RouteWindow(
                :pair; from, until = (:recovered,),
                kernel = Exponential(0.1), reach = [[2], [1]]
            )
            st = simulate(
                ModelSpec(RoutedNetwork([w]); progression = seir);
                n_initial = 1, rng = StableRNG(1)
            )
            maximum(ind.infection_time for ind in individuals(st))
        end
        @test contact_time(nothing) >= 5.0
        @test contact_time(:infection) < 5.0
    end

    @testset "RoutedNetwork: construction" begin
        a = ring_adjacency(6)
        w(name, adj) = RouteWindow(
            name; until = (:recovered,),
            kernel = Exponential(2.0), reach = adj
        )
        m = RoutedNetwork([w(:a, a), w(:b, a)])
        @test m.n == 6
        @test occursin("RoutedNetwork", repr(m))
        @test occursin(":a", repr(m))
        @test EpiBranch.supplies_contacts(m)
        # a model-level start fills in routes that leave theirs unset, so the
        # stored routes are the ones the simulation runs
        mf = RoutedNetwork(
            [
                w(:a, a), RouteWindow(
                    :b; from = :died, kernel = Exponential(1.0),
                    reach = a
                ),
            ];
            from = :onset
        )
        @test mf.windows[1].window.from === :onset
        @test mf.windows[2].window.from === :died
        # routes must agree on the node set, and there must be at least one
        @test_throws ArgumentError RoutedNetwork([w(:a, a), w(:b, ring_adjacency(5))])
        @test_throws ArgumentError RoutedNetwork(RouteWindow[])
        # a reach that is not an adjacency list is rejected
        @test_throws ArgumentError RoutedNetwork(
            [
                RouteWindow(
                    :x;
                    kernel = Exponential(1.0), reach = :not_an_adjacency
                ),
            ]
        )
        # as on NetworkProcess, the importation window must be non-negative
        @test_throws ArgumentError RoutedNetwork([w(:a, a)]; introductions = IntroductionHazard(rate = 0.0, until = -1.0))
        @test_throws ArgumentError RoutedNetwork([w(:a, a)]; introductions = IntroductionHazard(rate = 0.0, until = NaN))
        # an external_hazard vector not matching the node count is rejected
        @test RoutedNetwork([w(:a, a)]; introductions = IntroductionHazard(rate = fill(0.01, 6))) isa
            RoutedNetwork
        @test_throws DimensionMismatch RoutedNetwork(
            [w(:a, a)]; introductions = IntroductionHazard(rate = fill(0.01, 5))
        )
    end

    @testset "RoutedNetwork: lazy population" begin
        n = 1000
        calls = Ref(0)
        w(name) = RouteWindow(
            name; until = (:recovered,), kernel = Exponential(1.5), reach = ring_adjacency(n, 2)
        )
        build() = ModelSpec(
            RoutedNetwork([w(:community)]);
            progression = _sir(Exponential(4.0)), attributes = (rng, ind) -> (calls[] += 1)
        )
        calls[] = 0
        lazy = simulate(build(); rng = StableRNG(1), n_initial = 1)
        @test 0 < calls[] < n_infected(lazy) * 10

        untouched = findfirst(ind -> !is_infected(ind) && ind.id == 0, individuals(lazy))
        @test untouched !== nothing

        EpiBranch.realise!(lazy)
        @test calls[] == n
    end

    @testset "RoutedNetwork: a route that proposes its own contacts" begin
        community(reach; kernel = nothing) = RouteWindow(
            :community; until = (:recovered,), kernel = kernel, reach = reach
        )
        # its own `kernel` would go unused, so it is refused rather than
        # silently ignored
        @test_throws ArgumentError RoutedNetwork(
            [community(_EveryoneElse(0.05, 10); kernel = Exponential(1.0))]
        )
        # with no adjacency list anywhere to read the node count from, `n`
        # must be given
        @test_throws ArgumentError RoutedNetwork([community(_EveryoneElse(0.05, 10))])
        m = RoutedNetwork([community(_EveryoneElse(0.05, 10))]; n = 10)
        @test m.n == 10
        # `n` is cross-checked against an adjacency route alongside it
        mixed = RoutedNetwork(
            [
                RouteWindow(:household; until = (:recovered,), kernel = Exponential(2.0), reach = ring_adjacency(10)),
                community(_EveryoneElse(0.05, 10)),
            ];
            n = 10
        )
        @test mixed.n == 10
        @test_throws ArgumentError RoutedNetwork(
            [
                RouteWindow(:household; until = (:recovered,), kernel = Exponential(2.0), reach = ring_adjacency(10)),
                community(_EveryoneElse(0.05, 10)),
            ];
            n = 11
        )

        prog = _sir(5.0)
        state = simulate(ModelSpec(m; progression = prog); n_initial = 1, rng = StableRNG(1))
        @test 1 < state.cumulative_cases <= 10
        @test all(
            ind.state[:infection_route] == :community
                for ind in individuals(state) if !get(ind.state, :index, false) && is_infected(ind)
        )
    end

    @testset "RoutedNetwork: tracing a self-proposing route reads back its own proposals" begin
        # At this rate every window of length 10 reaches every other node, so
        # the proposed set is deterministic enough to check against what a
        # fresh walk would find.
        route = _EveryoneElse(1000.0, 5)
        w = RouteWindow(:community; until = (:recovered,), kernel = nothing, reach = route)
        wrapped = EpiBranch._route_targets(w, true)
        @test EpiBranch.proposes_own_contacts(wrapped)
        state = (; individuals = Dict(id => Individual(; id = id) for id in 1:5), rng = StableRNG(1))
        contacts = EpiBranch.propose_along(wrapped, 1, state, 0.0, 10.0, false, false)
        @test sort(first.(contacts)) == [2, 3, 4, 5]
        @test sort(wrapped.proposed[1]) == [2, 3, 4, 5]
        # a second call for the same infector, as a resumed redraw makes
        # (`EpiBranch.resume_route!`), adds to what is recorded rather than
        # replacing it
        EpiBranch.propose_along(wrapped, 1, state, 10.0, 20.0, false, false)
        @test sort(wrapped.proposed[1]) == [2, 2, 3, 3, 4, 4, 5, 5]
        # with no intervention tracing, nothing is recorded
        untraced = EpiBranch._route_targets(w, false)
        EpiBranch.propose_along(untraced, 1, state, 0.0, 10.0, false, false)
        @test isempty(untraced.proposed)
        # `_route_contacts` reads the recorded proposals back, not `w.reach`
        ind = Individual(; id = 1)
        ind.infection_time = 0.0
        named = EpiBranch._route_contacts([(w, wrapped)], (), ind, 1, StableRNG(1))
        @test sort(first.(named)) == [2, 3, 4, 5]
    end

    @testset "RoutedNetwork: a self-proposing route traces every case end to end" begin
        # A simulated run with `ContactTracing` reads back each case's own
        # proposals for tracing, so tracing a just-settled case must not
        # depend on a route having already opened for it.
        route = _EveryoneElse(1000.0, 20)
        w = RouteWindow(:community; until = (:recovered,), kernel = nothing, reach = route)
        m = RoutedNetwork([w]; n = 20)
        model = ModelSpec(
            m;
            progression = [
                Transition(:recovered; from = :infection, delay = 5.0, terminal = true),
            ],
            interventions = [
                ContactTracing(
                    eligibility = TraceEveryone(), probability = 1.0,
                    delay = Dirac(0.0), action = Quarantine(duration = Inf)
                ),
            ]
        )
        state = simulate(model; n_initial = 1, rng = StableRNG(1))
        @test state.cumulative_cases == 20
        @test count(is_traced, individuals(state)) == 20
    end

    @testset "RoutedNetwork: a self-proposing route with a never-closing window continues" begin
        # Mass action (`EpiBranch.MassAction`) only samples a window with no
        # natural close up to the race's time limit, and must redraw what it
        # left past that on `simulate(model, state; max_time)` (`EpiBranch`'s
        # own continuation tests). Wrapped in a route's `_TracedProposals` for
        # tracing, as every self-proposing route is, that redraw must still
        # reach the mass action underneath.
        n, β = 1500, 0.3
        routed_model() = begin
            state = EpiBranch.new_state(
                HomogeneousProcess(transmission_rate = β, population_size = n),
                Transition[], NoAttributes(), StableRNG(0)
            )
            EpiBranch.add_individuals!(state, n, AbstractIntervention[])
            route = EpiBranch.MassAction(state, collect(1:n); rate = (_, _) -> β / n)
            w = RouteWindow(:community; kernel = nothing, reach = route)
            ModelSpec(RoutedNetwork([w]; n = n))
        end
        final_size(seed; split) = begin
            if split === nothing
                simulate(
                    routed_model(); max_time = 20.0, n_initial = 5, rng = StableRNG(seed)
                ).cumulative_cases
            else
                model = routed_model()
                state = simulate(model; max_time = split, n_initial = 5, rng = StableRNG(seed))
                simulate(model, state; max_time = 20.0).cumulative_cases
            end
        end
        direct = [final_size(s; split = nothing) for s in 1:150]
        continued = [final_size(s; split = 4.0) for s in 1:150]
        @test isapprox(sum(direct) / length(direct), sum(continued) / length(continued); rtol = 0.1)
    end

    @testset "RoutedNetwork: conditioned simulation" begin
        # `condition` retries until the outbreak size falls in the range
        route = RouteWindow(
            :ring; until = (:recovered,), kernel = Exponential(0.5),
            reach = ring_adjacency(40)
        )
        m = ModelSpec(RoutedNetwork([route]); progression = _sir(20.0))
        state = simulate(m; condition = 5:40, n_initial = 1, rng = StableRNG(1))
        @test state.cumulative_cases in 5:40
    end

    @testset "RoutedNetwork: one route traces as NetworkProcess" begin
        # A single route opening at the infectious start is a NetworkProcess, so
        # isolation and tracing must give the same outbreaks, including under a
        # latent period where a case can isolate before it becomes infectious.
        adj = ring_adjacency(80)
        k = Exponential(1.0)
        prog = [
            Transition(:onset; from = :infection, delay = 1.0),
            Transition(:infectious; from = :infection, delay = 3.0),
            Transition(:recovered; from = :infection, delay = 12.0, terminal = true),
        ]
        ivs = [
            Isolation(delay = Exponential(0.5), duration = Inf),
            ContactTracing(
                probability = 1.0,
                delay = Exponential(0.5), action = Quarantine(duration = Inf)
            ),
        ]
        routed = RoutedNetwork(
            [
                RouteWindow(
                    :all; until = (:recovered,),
                    kernel = k, reach = adj
                ),
            ]
        )
        plain = NetworkProcess(adj, k; until = (:recovered,))
        run(proc, s) = simulate(
            ModelSpec(proc; progression = prog, interventions = ivs);
            n_initial = 2, rng = StableRNG(s)
        )
        for s in 1:10
            a, b = run(routed, s), run(plain, s)
            @test a.cumulative_cases == b.cumulative_cases
            @test count(is_traced, individuals(a)) == count(is_traced, individuals(b))
        end
        @test sum(count(is_traced, run(routed, s).individuals) for s in 1:10) > 0
    end

    @testset "RoutedNetwork: route kernel resolves per pair, matching NetworkProcess" begin
        # A route's kernel must be resolved for the pair exactly as
        # `NetworkProcess` resolves its edge kernel, so a covariate callable, a
        # `PairKernel` with or without a calendar schedule and a per-edge vector
        # all behave the same on a route as on a plain network over the same
        # graph.
        adj = ring_adjacency(30)
        covariates = 0.5 .+ rand(StableRNG(7), 30)
        callable(i, j) = Exponential(0.3 * covariates[j])
        contextual = PairKernel(c -> Exponential(0.3 * covariates[c.susceptible]))
        calendar = PairKernel(
            c -> Exponential(0.3 * covariates[c.susceptible]);
            calendar = Steps([3.0], [1.0, 0.5])
        )
        per_edge = [
            [Exponential(0.2 + 0.1 * mod1(i + k, 5)) for k in eachindex(adj[i])]
                for i in eachindex(adj)
        ]

        run(proc, s) = simulate(
            ModelSpec(proc; progression = _sir(6.0)); n_initial = 2, rng = StableRNG(s)
        )
        for k in (callable, contextual, calendar, per_edge)
            routed = RoutedNetwork(
                [RouteWindow(:all; until = (:recovered,), kernel = k, reach = adj)]
            )
            plain = NetworkProcess(adj, k; until = (:recovered,))
            for s in 1:5
                a, b = run(routed, s), run(plain, s)
                @test a.cumulative_cases == b.cumulative_cases
                @test [i.infection_time for i in individuals(a)] ==
                    [i.infection_time for i in individuals(b)]
            end
        end

        # A kernel reading host records is refused rather than resolved. The
        # race redraws pending contacts from one set of watched records, and
        # several routes can carry several such kernels, so resolving per pair
        # would draw a route's contacts from whatever the records held when
        # they were proposed. `NetworkProcess` takes the same kernel.
        live = PairKernel(
            (c, a, b) -> Exponential(1.0 + a.tick);
            state = ind -> (tick = get(ind.state, :tick, 0)::Int,), watches = (:tick,)
        )
        live_run(proc, s) = simulate(
            ModelSpec(proc; progression = _sir(6.0), interventions = [_TickHosts()]);
            n_initial = 2, rng = StableRNG(s)
        )
        routed_live = RoutedNetwork(
            [RouteWindow(:all; until = (:recovered,), kernel = live, reach = adj)]
        )
        for s in 1:5
            a = live_run(routed_live, s)
            b = live_run(NetworkProcess(adj, live; until = (:recovered,)), s)
            @test a.cumulative_cases == b.cumulative_cases
            @test isequal(
                [i.infection_time for i in individuals(a)],
                [i.infection_time for i in individuals(b)]
            )
        end

        # The declaration is a promise the race checks: a kernel reading
        # `:tick` without declaring it is caught rather than left to keep the
        # contacts it first drew.
        undeclared = PairKernel((c, a, b) -> Exponential(0.3 * (1 + a.tick)); state = ind -> (tick = get(ind.state, :tick, 0)::Int,), watches = ())
        stale = RoutedNetwork(
            [RouteWindow(:all; until = (:recovered,), kernel = undeclared, reach = adj)]
        )
        @test_throws "watches" live_run(stale, 1)

        # A per-edge kernel of the wrong shape names the route it came from.
        bad = try
            RoutedNetwork(
                [
                    RouteWindow(
                        :community; until = (:recovered,),
                        kernel = [[Exponential(1.0)] for _ in adj], reach = adj
                    ),
                ]
            )
            nothing
        catch e
            e
        end
        @test bad isa ArgumentError
        @test occursin("route :community", bad.msg)
    end

    @testset "RoutedNetwork: a record moves only the routes that read it" begin
        # Each route declares the records its own kernel reads, so a record
        # that moves reaches the pairs of the routes reading it and no others.
        # Redrawing a route takes random numbers and moves its contacts, so a
        # route watching a record nothing touches must give the same outbreak
        # as one watching nothing at all.
        adj = ring_adjacency(24)
        far = [[mod1(i + 7, 24), mod1(i - 7, 24)] for i in 1:24]
        moving = PairKernel((c, a, b) -> Exponential(0.4 * (1 + a.tick)); state = ind -> (tick = get(ind.state, :tick, 0)::Int,), watches = (:tick,))
        quiet(watches) = PairKernel((c, a, b) -> Exponential(0.6); state = ind -> (quiet = get(ind.state, :quiet, 0)::Int,), watches)
        two_routes(watches) = ModelSpec(
            RoutedNetwork(
                [
                    RouteWindow(
                        :moving; until = (:recovered,), kernel = moving, reach = adj
                    ),
                    RouteWindow(
                        :quiet; until = (:recovered,), kernel = quiet(watches),
                        reach = far
                    ),
                ]
            );
            progression = _sir(6.0), interventions = [_TickHosts()]
        )
        for s in 1:5
            declared = simulate(two_routes((:quiet,)); n_initial = 2, rng = StableRNG(s))
            silent = simulate(two_routes(()); n_initial = 2, rng = StableRNG(s))
            @test isequal(
                [i.infection_time for i in individuals(declared)],
                [i.infection_time for i in individuals(silent)]
            )
        end
        # The other direction: a record only the second route reads redraws
        # that route's contacts, and the first route hears nothing about it.
        # Both routes read a record here, so the first route's own pending
        # contact is what shows that the keying is by record and not by route:
        # it keeps its draw whether or not the second route's is redrawn.
        two_atoms(watches; flagged = true) = ModelSpec(
            RoutedNetwork(
                [
                    RouteWindow(
                        :early; until = (:recovered,),
                        kernel = PairKernel(
                            (c, a, b) -> c.susceptible == 2 ? Dirac(0.5) : Exponential(2.0);
                            state = ind -> (quiet = get(ind.state, :quiet, 0)::Int,),
                            watches = (:quiet,)
                        ),
                        reach = [[2, 4], [1], Int[], [1], Int[]]
                    ),
                    RouteWindow(
                        :late; until = (:recovered,),
                        kernel = PairKernel(
                            (c, a, b) -> Dirac(b.flag == 0 ? 5.0 : 1.0);
                            state = ind -> (flag = get(ind.state, :flag, 0)::Int,),
                            watches = watches
                        ),
                        reach = [[3], Int[], [1], Int[], Int[]]
                    ),
                ]
            );
            progression = _sir(6.0),
            interventions = flagged ? AbstractIntervention[_FlagHosts()] : AbstractIntervention[]
        )
        atom_times(watches; flagged = true) = [
            i.infection_time
                for i in simulate(
                    two_atoms(watches; flagged); initial_cases = [1], rng = StableRNG(7)
                ).individuals
        ]
        declared_times = atom_times((:flag,))
        unmoved_times = atom_times((:flag,); flagged = false)
        # The second route follows the record it declares, and leaves its
        # contact alone when nothing ever writes it.
        @test declared_times[3] == 1.0
        @test unmoved_times[3] == 5.0
        # The first route's own pending contact is unaffected either way: hosts
        # 2 and 4 keep the times they were drawn at. Were the race to
        # invalidate by route, `:flag` moving would redraw these too.
        @test declared_times[4] == unmoved_times[4]
        @test isequal(declared_times[1:2], unmoved_times[1:2])
        # Reading `:flag` without declaring it is caught rather than left to
        # keep a stale draw.
        @test_throws "watches" atom_times(())

        # Both routes reach cases, so the first comparison has something in it.
        reached = simulate(two_routes((:quiet,)); n_initial = 2, rng = StableRNG(1))
        routes = [get(i.state, :infection_route, nothing) for i in individuals(reached)]
        @test :moving in routes
        @test :quiet in routes
    end

    @testset "RoutedNetwork: a pair reachable on two routes draws apart under CommonRandomNumbers" begin
        # Both routes connect the same pair, but only the first route's kernel
        # reads a record a scenario might move. Under common random numbers,
        # the second route's draw for that pair must stay put whatever the
        # first route's draw does, or the two routes are not apart.
        moved = PairKernel(
            (c, a, b) -> a.mode == 0 ? Dirac(1000.0) : Exponential(1000.0);
            state = ind -> (mode = get(ind.state, :mode, 0)::Int,), watches = (:mode,)
        )
        steady = Exponential(0.5)
        two_routes(ivs) = ModelSpec(
            RoutedNetwork(
                [
                    RouteWindow(:moved; until = (:recovered,), kernel = moved, reach = [[2], [1]]),
                    RouteWindow(:steady; until = (:recovered,), kernel = steady, reach = [[2], [1]]),
                ]
            );
            progression = _sir(5.0), interventions = ivs
        )
        infection_time(ivs) = simulate(
            two_routes(ivs); initial_cases = [1], rng = CommonRandomNumbers(11)
        ).individuals[2].infection_time
        baseline = infection_time(AbstractIntervention[])
        scenario = infection_time([_SetMode(1)])
        @test baseline == scenario
    end

    @testset "RoutedNetwork: a route's infectiousness start does not delay tracing" begin
        # Setting `from = :onset` on each route or on the model describes the
        # same outbreak, and both trace household and community contacts from
        # infection, as NetworkProcess does.
        adj = ring_adjacency(80)
        k = Exponential(1.0)
        prog = [
            Transition(:onset; from = :infection, delay = Uniform(2.0, 6.0)),
            Transition(:recovered; from = :infection, delay = 12.0, terminal = true),
        ]
        ivs = [
            Isolation(delay = Exponential(1.0), duration = Inf),
            ContactTracing(
                probability = 1.0,
                delay = Exponential(0.5), action = Quarantine(duration = Inf)
            ),
        ]
        on_route = RoutedNetwork(
            [
                RouteWindow(
                    :all; from = :onset,
                    until = (:recovered,), kernel = k, reach = adj
                ),
            ]
        )
        on_model = RoutedNetwork(
            [
                RouteWindow(
                    :all; until = (:recovered,),
                    kernel = k, reach = adj
                ),
            ];
            from = :onset
        )
        run(proc, s) = simulate(
            ModelSpec(proc; progression = prog, interventions = ivs);
            n_initial = 2, rng = StableRNG(s)
        )
        for s in 1:10
            a, b = run(on_route, s), run(on_model, s)
            @test a.cumulative_cases == b.cumulative_cases
            @test count(is_traced, individuals(a)) == count(is_traced, individuals(b))
        end
    end

    @testset "RoutedNetwork: tracing follows only opened routes" begin
        # Node 1 lives with node 2 and would meet node 3 only at its funeral.
        # Nobody dies, so no funeral route ever opens and node 3 is never a
        # contact of anyone: tracing must not reach it, whichever node is the
        # index case.
        household = RouteWindow(
            :household; until = (:recovered,),
            kernel = Exponential(1.0), reach = [[2], [1], Int[]]
        )
        funeral = RouteWindow(
            :funeral; from = :died, until = (:recovered,),
            kernel = Exponential(1.0), reach = [[3], Int[], [1]], contacts_from = :died
        )
        clinical = clinical_presentation(
            incubation_period = LogNormal(0.0, 0.3),
            prob_asymptomatic = 0.0
        )
        m = ModelSpec(
            RoutedNetwork([household, funeral]);
            progression = _sir(10.0), attributes = clinical,
            interventions = [
                Isolation(delay = Exponential(0.5), duration = Inf),
                ContactTracing(
                    probability = 1.0,
                    delay = Exponential(0.5), action = Quarantine(duration = Inf)
                ),
            ]
        )
        for s in 1:20
            st = simulate(m; n_initial = 1, rng = StableRNG(s))
            @test !is_traced(individuals(st)[3])
            # node 3's own funeral route never opens either
            is_infected(individuals(st)[3]) && @test !is_traced(individuals(st)[1])
        end
    end

    @testset "RoutedNetwork: a late-opening route is traced once it opens" begin
        # Node 1 dies on day 8 and meets node 3 only at its funeral. It isolates
        # and is traced long before that, but node 3 cannot be reached before
        # the funeral, while its household contact node 2 is reached at once.
        household = RouteWindow(
            :household; until = (:died,),
            kernel = Exponential(1.0), reach = [[2], [1], Int[]]
        )
        funeral = RouteWindow(
            :funeral; from = :died, until = (),
            kernel = Exponential(1.0), reach = [[3], Int[], [1]], contacts_from = :died
        )
        m = ModelSpec(
            RoutedNetwork([household, funeral]);
            progression = [
                Transition(:onset; from = :infection, delay = 0.5),
                Transition(:died; from = :infection, delay = 8.0, terminal = true),
            ],
            interventions = [
                OnRoutes(Isolation(delay = Exponential(0.5), duration = Inf), (:household,)),
                ContactTracing(
                    probability = 1.0,
                    delay = Exponential(0.5), action = Quarantine(duration = Inf)
                ),
            ]
        )
        checked = 0
        for s in 1:60
            st = simulate(m; n_initial = 1, rng = StableRNG(s))
            case = individuals(st)[1]
            (get(case.state, :index, false) && is_traced(individuals(st)[3])) || continue
            checked += 1
            died = case.state[:died_time]
            # a quarantined contact's isolation time is its trace time, and the
            # trace delay runs from the funeral rather than being absorbed by
            # the case's much earlier isolation
            @test isolation_time(individuals(st)[3]) > died
            @test isolation_time(individuals(st)[2]) < died
        end
        @test checked > 0

        # A safe burial: the funeral route is cut by isolation too, so a case
        # isolated before it dies never holds a funeral and its funeral
        # neighbour is never traced.
        safe = RouteWindow(
            :funeral; from = :died,
            kernel = Exponential(1.0), reach = [[3], Int[], [1]], contacts_from = :died
        )
        m_safe = ModelSpec(
            RoutedNetwork([household, safe]);
            progression = m.progression,
            interventions = [
                Isolation(delay = Exponential(0.5), duration = Inf),
                m.interventions[2],
            ]
        )
        isolated_first = 0
        for s in 1:60
            st = simulate(m_safe; n_initial = 1, rng = StableRNG(s))
            case = individuals(st)[1]
            get(case.state, :index, false) || continue
            isolation_time(case) < case.state[:died_time] || continue
            isolated_first += 1
            @test !is_traced(individuals(st)[3])
        end
        @test isolated_first > 0
    end

    @testset "RoutedNetwork: naming contacts draws only when a route is uncertain" begin
        ind = Individual(id = 1)
        ind.infection_time = 0.0
        named(ws, rng) = EpiBranch._route_contacts(
            [(w, EpiBranch._route_targets(w, false)) for w in ws], (), ind, 1, rng
        )
        route(name, adj, p) = RouteWindow(
            name; until = (:recovered,),
            kernel = Exponential(1.0), reach = adj, traceable = p
        )
        # node 2 is on both routes, node 3 only on the first, node 4 only on the second
        a = [[2, 3], Int[], Int[], Int[]]
        b = [[2, 4], Int[], Int[], Int[]]

        # routes at 1 and 0 decide without using the random number generator
        rng, untouched = StableRNG(7), StableRNG(7)
        @test first.(named([route(:a, a, 1.0), route(:b, b, 0.0)], rng)) == [2, 3]
        @test rand(rng) == rand(untouched)
        rng, untouched = StableRNG(7), StableRNG(7)
        @test first.(named([route(:a, a, 1.0), route(:b, b, 1.0)], rng)) == [2, 3, 4]
        @test rand(rng) == rand(untouched)
        rng, untouched = StableRNG(7), StableRNG(7)
        @test isempty(named([route(:a, a, false), route(:b, b, false)], rng))
        @test rand(rng) == rand(untouched)

        # node 2 is certain through the first route, so only node 4 needs a draw
        rng, untouched = StableRNG(7), StableRNG(7)
        named([route(:a, a, 1.0), route(:b, b, 0.5)], rng)
        rand(untouched)
        @test rand(rng) == rand(untouched)
    end

    @testset "RoutedNetwork: a contact is named with the highest route probability" begin
        # Node 2 is a standing contact on a route naming it 20% of the time, and
        # a funeral contact from day 5 on a route naming it 90% of the time. One
        # draw decides both, so it is named 90% of the time: from infection
        # whenever the first route names it, and otherwise from the funeral.
        ind = Individual(id = 1)
        ind.infection_time = 0.0
        ind.state[:died_time] = 5.0
        standing = RouteWindow(
            :household; kernel = Exponential(1.0),
            reach = [[2], [1]], traceable = 0.2
        )
        funeral = RouteWindow(
            :funeral; from = :died, kernel = Exponential(1.0),
            reach = [[2], [1]], contacts_from = :died, traceable = 0.9
        )
        rng = StableRNG(11)
        reps = 20_000
        routes = [(w, EpiBranch._route_targets(w, false)) for w in (standing, funeral)]
        draws = [
            EpiBranch._route_contacts(routes, (), ind, 1, rng)
                for _ in 1:reps
        ]
        @test all(d -> length(d) <= 1, draws)
        named = count(!isempty, draws) / reps
        from_infection = count(d -> !isempty(d) && d[1][2] == -Inf, draws) / reps
        from_funeral = count(d -> !isempty(d) && d[1][2] == 5.0, draws) / reps
        @test isapprox(named, 0.9; atol = 0.015)
        @test isapprox(from_infection, 0.2; atol = 0.015)
        @test isapprox(from_funeral, 0.7; atol = 0.015)
    end

    @testset "RoutedNetwork: an untraceable route's contacts are never traced" begin
        # Households of four, and a community route linking each node to one node
        # in each neighbouring household. With the community route untraceable,
        # every traced contact must have been traced from a household member.
        nh, hs = 30, 4
        n = nh * hs
        hh_of(i) = (i - 1) ÷ hs
        hh = [[j for j in (hh_of(i) * hs + 1):(hh_of(i) * hs + hs) if j != i] for i in 1:n]
        comm = [[mod1(i + hs, n), mod1(i - hs, n)] for i in 1:n]
        clinical = clinical_presentation(
            incubation_period = LogNormal(1.0, 0.3),
            prob_asymptomatic = 0.0
        )
        ivs = [
            Isolation(
                delay = Exponential(1.0),
                test_sensitivity = 1.0, duration = Inf
            ),
            ContactTracing(
                probability = 1.0,
                delay = Exponential(0.5), action = Quarantine(duration = Inf)
            ),
        ]
        build(p) = ModelSpec(
            RoutedNetwork(
                [
                    RouteWindow(
                        :household; until = (:recovered,),
                        kernel = Weibull(1.5, 4.0), reach = hh
                    ),
                    RouteWindow(
                        :community; until = (:recovered,),
                        kernel = Exponential(3.0), reach = comm, traceable = p
                    ),
                ]
            );
            progression = _sir(10.0), interventions = ivs, attributes = clinical
        )
        pairs(p) = [
            (ind.id, ind.state[:traced_by])
                for s in 1:30
                for ind in simulate(
                    build(p); n_initial = 2,
                    rng = StableRNG(s)
                ).individuals if is_traced(ind)
        ]

        untraceable = pairs(0.0)
        @test !isempty(untraceable)
        @test all(p -> hh_of(p[1]) == hh_of(p[2]), untraceable)
        # with the community route traceable, tracing also crosses households
        @test any(p -> hh_of(p[1]) != hh_of(p[2]), pairs(1.0))
    end

    @testset "RoutedNetwork: route and tracing probabilities multiply" begin
        # A seed on a complete graph with contact too slow to transmit: none of
        # its neighbours is infected before tracing reaches them, so the fraction
        # traced is the route's naming probability times the tracing probability.
        n = 60
        adj = [[j for j in 1:n if j != i] for i in 1:n]
        clinical = clinical_presentation(
            incubation_period = LogNormal(0.0, 0.3),
            prob_asymptomatic = 0.0
        )
        ivs = [
            Isolation(
                delay = Exponential(0.5),
                test_sensitivity = 1.0, duration = Inf
            ),
            ContactTracing(
                probability = 0.5,
                delay = Exponential(0.5), action = Quarantine(duration = Inf)
            ),
        ]
        m = ModelSpec(
            RoutedNetwork(
                [
                    RouteWindow(
                        :all; until = (:recovered,),
                        kernel = Exponential(1.0e9), reach = adj, traceable = 0.4
                    ),
                ]
            );
            progression = _sir(5.0), interventions = ivs, attributes = clinical
        )
        seeds = 200
        traced = sum(
            count(is_traced, simulate(m; n_initial = 1, rng = StableRNG(s)).individuals)
                for s in 1:seeds
        )
        # 11,800 contacts at probability 0.2; the tolerance is about five
        # standard deviations
        @test isapprox(traced / (seeds * (n - 1)), 0.2; atol = 0.02)
    end

    @testset "contact tracing" begin
        # A node's contacts are its graph neighbours, so tracing reaches them
        # and quarantining closes their own infectious window in turn.
        adj = ring_adjacency(120)
        clinical = clinical_presentation(
            incubation_period = LogNormal(1.0, 0.3),
            prob_asymptomatic = 0.0
        )
        iso = Isolation(
            delay = Exponential(2.0),
            test_sensitivity = 1.0, duration = Inf
        )
        ct = ContactTracing(
            probability = 1.0,
            delay = Exponential(0.5), action = Quarantine(duration = Inf)
        )

        build(ivs) = ModelSpec(
            NetworkProcess(adj, Exponential(2.0));
            progression = _sir(12.0), interventions = ivs, attributes = clinical
        )
        meansize(ivs) = sum(
            simulate(
                build(ivs); n_initial = 1,
                rng = StableRNG(s)
            ).cumulative_cases for s in 1:60
        ) / 60

        # Tracing gives a real reduction on top of isolation alone.
        @test meansize([iso, ct]) < meansize([iso])

        # Contacts are actually marked, and a quarantined contact carries a
        # finite isolation time for the window to close on.
        st = simulate(build([iso, ct]); n_initial = 1, rng = StableRNG(3))
        traced = filter(is_traced, individuals(st))
        @test !isempty(traced)
        @test all(is_quarantined, traced)
        @test all(t -> isfinite(isolation_time(t)), traced)

        # Tracing must never *delay* isolation. A quarantine is written on a
        # contact before that contact resolves its own isolation, so unless the
        # self-reporting pathway is still allowed to win, a late trace would
        # replace an earlier self-report and make the outbreak bigger. With a
        # trace delay long enough that tracing can never help, the outbreak must
        # be no worse than isolation alone.
        late = ContactTracing(
            probability = 1.0,
            delay = Exponential(500.0), action = Quarantine(duration = Inf)
        )
        @test meansize([iso, late]) <= meansize([iso]) * 1.05

        # Exposure-dependent eligibility applies too: a dose given to a
        # still-pending member is admitted as though the window were open,
        # and reconsidered once the race settles that member's own
        # infection, the same way a post-exposure dose already was.
        windowed = RingVaccination(leaky_efficacy = 0.8, eligibility_window = 21.0)
        dosed_within_window = @test_logs min_level = Base.CoreLogging.Warn simulate(
            build([iso, ct, windowed]); n_initial = 1, rng = StableRNG(4)
        )
        vaccinated = filter(is_vaccinated, individuals(dosed_within_window))
        @test !isempty(vaccinated)
        # A vaccinated contact never itself infected (`infection_time` is
        # `NaN`) satisfies any window vacuously, as `_within_window` says.
        @test all(
            ind -> isnan(ind.infection_time) ||
                ind.state[:vaccination_time] - ind.infection_time <= 21.0,
            vaccinated
        )

        # `MassVaccination` declares `acts_on_population`, so the race offers
        # it to every member before it starts, without needing the contacts
        # the network does name.
        mv = MassVaccination(leaky_efficacy = 0.8, eligibility_time = 0.0)
        dosed = @test_logs min_level = Base.CoreLogging.Warn simulate(
            build([iso, ct, mv]); n_initial = 1, rng = StableRNG(4)
        )
        @test all(is_vaccinated, individuals(dosed))

        # Tracing and actions share the continuous-time candidate state. A
        # post-exposure dose applies too: a contact traced while still
        # pending is dosed, and the dose is reconsidered against its own
        # exposure once its infection settles.
        pep = RingVaccination(leaky_efficacy = 0.0, post_exposure_efficacy = 0.8)
        dosed = @test_logs min_level = Base.CoreLogging.Warn simulate(
            build([iso, ct, pep]); n_initial = 1, rng = StableRNG(4)
        )
        @test any(is_vaccinated, individuals(dosed))

        @test_logs min_level = Base.CoreLogging.Warn simulate(
            build([iso, ct, RingVaccination(leaky_efficacy = 0.8)]);
            n_initial = 1, rng = StableRNG(4)
        )
    end

    @testset "ContactTracing(depth = 2) reaches an uninfected contact's own contacts" begin
        # A path graph 1-2-3 with a kernel too slow to transmit: node 2 is
        # traced from node 1 but never becomes infected itself, so the race
        # never revisits it. A depth-2 ring must still grow through it to
        # reach node 3.
        proc = NetworkProcess([[2], [1, 3], [2]], Exponential(1.0e9))
        model = ModelSpec(
            proc;
            attributes = clinical_presentation(incubation_period = Dirac(2.0)),
            progression = [
                Transition(
                    :recovered; from = :infection, delay = 10.0,
                    terminal = true
                ),
            ],
            interventions = [
                Isolation(delay = Dirac(1.0), duration = Inf),
                ContactTracing(OnIsolation(), 1.0, Dirac(0.0), Quarantine(duration = Inf); depth = 2),
                RingVaccination(leaky_efficacy = 0.9),
            ]
        )
        st = simulate(model; initial_cases = [1], rng = StableRNG(1))
        @test !is_infected(individuals(st)[2])
        @test !is_infected(individuals(st)[3])
        @test is_traced(individuals(st)[2])
        @test is_traced(individuals(st)[3])
        @test is_vaccinated(individuals(st)[3])

        # depth 1 stops at the direct contact: node 3 is never reached.
        depth1 = ModelSpec(
            proc;
            attributes = model.attributes, progression = model.progression,
            interventions = [
                Isolation(delay = Dirac(1.0), duration = Inf),
                ContactTracing(OnIsolation(), 1.0, Dirac(0.0), Quarantine(duration = Inf); depth = 1),
                RingVaccination(leaky_efficacy = 0.9),
            ]
        )
        st1 = simulate(depth1; initial_cases = [1], rng = StableRNG(1))
        @test is_traced(individuals(st1)[2])
        @test !is_traced(individuals(st1)[3])
    end

    @testset "A depth-2 ring stops at its own depth through a member with budget left by an earlier ring" begin
        adj = [[2], [1, 3], [2, 4, 5], [3], [3, 6], [5]]
        model = ModelSpec(
            NetworkProcess(adj, Exponential(1.0e9));
            attributes = clinical_presentation(incubation_period = Dirac(2.0)),
            progression = [
                Transition(:recovered; from = :infection, delay = 10.0, terminal = true),
            ],
            interventions = [
                Isolation(delay = Dirac(1.0), duration = Inf),
                ContactTracing(OnIsolation(), 1.0, Dirac(0.0), FlagOnly(); depth = 2),
            ]
        )
        st = simulate(model; initial_cases = [1], rng = StableRNG(1))
        inds = individuals(st)
        @test [is_traced(i) for i in inds] == [false, true, true, false, false, false]
        # Person 3 has budget left by an earlier ring but is two hops from
        # person 1, so a second walk from person 1 must stop there.
        foreach(i -> delete!(i.state, :_ring_propagated), inds)
        inds[3].state[:_ring_remaining] = 1
        EpiBranch._walk_ring!(
            st, inds[1], model.interventions, (id, s) -> adj[id], Dict(i => i for i in 1:6)
        )
        @test [is_traced(i) for i in inds] == [false, true, true, false, false, false]
    end

    @testset "ContactTracing reaches a neighbour infected before the traced case" begin
        # Person 1 has no symptoms and infects person 2 before tracing from
        # person 2 ever begins. By the time person 1 is discovered as person
        # 2's neighbour, it is already a settled case. Person 4 is a
        # neighbour of person 1 only, and the kernel from 1 to 4 is
        # effectively infinite, so person 4 can never be infected. Reaching
        # person 4 is entirely down to the depth-2 ring growing through
        # person 1.
        adjacency = [[2, 4], [1, 3], [2], [1]]
        fast, never = Exponential(0.01), Exponential(1.0e9)
        kernel = [[fast, never], [never, never], [never], [never]]
        model = ModelSpec(
            NetworkProcess(adjacency, kernel);
            attributes = clinical_presentation(
                incubation_period = Dirac(1.0),
                prob_asymptomatic = (rng, ind) -> ind.id == 1 ? 1.0 : 0.0
            ),
            progression = [
                Transition(:recovered; from = :infection, delay = 10.0, terminal = true),
            ],
            interventions = [
                Isolation(delay = Dirac(0.0), duration = Inf),
                ContactTracing(
                    OnSymptomOnset(), 1.0, Dirac(0.0), Quarantine(duration = Inf); depth = 2
                ),
            ]
        )
        st = simulate(model; initial_cases = [1], rng = StableRNG(1))
        @test is_infected(individuals(st)[1])
        @test is_infected(individuals(st)[2])
        @test !is_infected(individuals(st)[4])
        @test is_traced(individuals(st)[1])
        @test is_traced(individuals(st)[4])
    end

    @testset "Whether a ring member is interviewed again is the policy's call" begin
        # Same path graph, but with a kernel fast enough that node 2 sometimes
        # becomes infected itself. Node 2's contact (node 3) can then be reached
        # twice: once through ring propagation while node 2 is still an
        # uninfected ring member, and again when the race settles node 2 as an
        # infected, eligible case and traces from it directly.
        #
        # The second attempt is the default, because a ring member that turns
        # out to be a case is a case like any other and the documented contract
        # gives it a fresh ring. Excluding a case that was already traced is an
        # eligibility question, so `!PreviouslyTraced()` expresses the
        # interview-once policy and the engine holds no opinion either way.
        proc = NetworkProcess([[2], [1, 3], [2]], Exponential(1.0))
        function counts(eligibility)
            seen = Int[]
            for seed in 1:200
                action = _CountingAction()
                model = ModelSpec(
                    proc;
                    attributes = clinical_presentation(incubation_period = Dirac(2.0)),
                    progression = [
                        Transition(
                            :recovered; from = :infection, delay = 10.0,
                            terminal = true
                        ),
                    ],
                    interventions = [
                        Isolation(delay = Dirac(1.0), duration = Inf),
                        ContactTracing(eligibility, 1.0, Dirac(0.0), action; depth = 2),
                    ]
                )
                simulate(model; initial_cases = [1], rng = StableRNG(seed))
                append!(seen, values(action.counts))
            end
            return seen
        end

        # Interview once: no contact is ever acted on twice.
        @test all(<=(1), counts(OnIsolation() & !PreviouslyTraced()))

        # Re-interviewing, the default: a contact reached as a ring member and
        # then traced again from the same node once it is a case of its own.
        @test any(>(1), counts(OnIsolation()))
    end
end

@testset "Uncovered terminal state warns" begin
    adjacency = [[2], [1]]
    # `:censored` is a terminal transition `until` does not list, so a case
    # reaching it would never have its window closed at the transmission
    # level: composing warns.
    censored = [
        Transition(:infectious; from = :infection, delay = 1.0),
        Transition(:recovered; from = :infectious, delay = 1.0, terminal = true),
        Transition(:censored; from = :infection, delay = 5.0, terminal = true),
    ]
    covered = [Transition(:recovered; from = :infection, delay = 1.0, terminal = true)]

    @testset "NetworkProcess" begin
        process = NetworkProcess(adjacency, Exponential(1.0))
        @test_logs (:warn, r":censored") match_mode = :any ModelSpec(
            process; progression = censored
        )
        matched = NetworkProcess(
            adjacency, Exponential(1.0);
            until = (:recovered, :died, :isolated, :censored)
        )
        @test_logs ModelSpec(matched; progression = censored)
        @test_logs ModelSpec(process; progression = covered)
    end

    @testset "RoutedNetwork warns per route" begin
        routed = RoutedNetwork(
            [
                RouteWindow(
                    :household; until = (:recovered,), reach = adjacency,
                    kernel = Exponential(1.0)
                ),
                RouteWindow(
                    :community; until = (:recovered, :censored), reach = adjacency,
                    kernel = Exponential(1.0)
                ),
            ]
        )
        # Only the :household route is missing :censored from its `until`.
        @test_logs (:warn, Regex(":censored.*route :household")) match_mode = :any ModelSpec(
            routed; progression = censored
        )
        @test_logs ModelSpec(routed; progression = covered)
    end

    @testset "a route's own from-state is not required in its until" begin
        # A funeral route that only opens at :died cannot sensibly also be
        # asked to close on :died: excluded from the check, not warned about.
        died = [
            Transition(:recovered; from = :infection, delay = 1.0, terminal = true),
            Transition(:died; from = :infection, delay = 2.0, terminal = true),
        ]
        funeral = RoutedNetwork(
            [
                RouteWindow(
                    :community; until = (:recovered, :died), reach = adjacency,
                    kernel = Exponential(1.0)
                ),
                RouteWindow(
                    :funeral; from = :died, until = (:recovered,), reach = adjacency,
                    kernel = Exponential(1.0)
                ),
            ]
        )
        @test_logs ModelSpec(funeral; progression = died)
    end
end

@testset "Chosen initial cases" begin
    adjacency = [Int[] for _ in 1:5]
    process = NetworkProcess(adjacency, Exponential(1.0))
    routed = RoutedNetwork(
        [
            RouteWindow(
                :contacts; reach = adjacency,
                kernel = Exponential(1.0)
            ),
        ]
    )
    infected_ids(state) = [i.id for i in individuals(state) if is_infected(i)]
    for model in (process, ModelSpec(process), routed, ModelSpec(routed))
        ids = [4, 2]
        state = simulate(model; initial_cases = ids, rng = StableRNG(7))
        @test infected_ids(state) == [2, 4]
        @test ids == [4, 2]
        @test all(
            i -> i.infection_time == 0 && i.parent_id == 0,
            filter(is_infected, individuals(state))
        )
        @test isempty(infected_ids(simulate(model; initial_cases = Int[], rng = StableRNG(7))))
        for parallel in (false, true)
            states = simulate(model, 4; initial_cases = ids, parallel, rng = StableRNG(8))
            @test all(s -> infected_ids(s) == [2, 4], states)
        end
        @test_throws ArgumentError simulate(model; initial_cases = [2, 2])
        @test_throws ArgumentError simulate(model; initial_cases = [0])
        @test_throws ArgumentError simulate(model; initial_cases = [6])
        @test_throws ArgumentError simulate(model; initial_cases = [2], n_initial = 1)
    end
    @test_throws ArgumentError simulate(BranchingProcess(Poisson(0.0)); initial_cases = [2])
    @test infected_ids(simulate(process; rng = StableRNG(42))) ==
        infected_ids(simulate(process; n_initial = 1, rng = StableRNG(42)))
    opts_ids = [2, 4]
    opts = EpiBranch.SimOpts(; initial_cases = opts_ids)
    push!(opts_ids, 5)
    @test opts.initial_cases == [2, 4]
end

@testset "Chosen initial cases with an external hazard" begin
    adjacency = [Int[] for _ in 1:5]
    external = NetworkProcess(adjacency, Exponential(1.0); introductions = IntroductionHazard(rate = 0.5, until = 5.0))
    state = simulate(external; initial_cases = [2], rng = StableRNG(7))
    @test is_infected(individuals(state)[2]) && individuals(state)[2].infection_time == 0
    # With the external hazard active on the rest of the network, some other
    # node is seeded too, which the disallowed combination could never produce.
    @test any(i -> is_infected(i) && i.id != 2, individuals(state))
end

@testset "max_time ends the network race at that time" begin
    # A ring lattice where each node meets its two neighbours on either side.
    n = 300
    adjacency = [[mod1(i + d, n) for d in (-2, -1, 1, 2)] for i in 1:n]
    spec = ModelSpec(
        NetworkProcess(adjacency, Exponential(1.0));
        progression = [
            Transition(
                :recovered; from = :infection, delay = 3.0,
                terminal = true
            ),
        ]
    )
    full = simulate(spec; n_initial = 3, rng = StableRNG(8))
    cut = @test_logs simulate(spec; n_initial = 3, max_time = 5.0, rng = StableRNG(8))
    by(state, t) = [is_infected(i) && i.infection_time <= t for i in individuals(state)]
    @test is_infected.(individuals(cut)) == by(full, 5.0)
    @test count(is_infected, individuals(cut)) < count(is_infected, individuals(full))
    # The race ran to extinction on its own, but the cut run was stopped with
    # candidates still pending, so only the full run is extinct.
    @test is_extinct(full)
    @test !is_extinct(cut)
end

@testset "a copy of a lazily populated network state continues like a deepcopy" begin
    n = 300
    adjacency = [[mod1(i + d, n) for d in (-2, -1, 1, 2)] for i in 1:n]
    spec = ModelSpec(
        NetworkProcess(adjacency, Exponential(1.0));
        progression = [Transition(:recovered; from = :infection, delay = 3.0, terminal = true)]
    )
    state = simulate(spec; n_initial = 3, max_time = 3.0, rng = StableRNG(8))
    deep = deepcopy(state)
    shallow = copy(state)
    simulate(spec, deep; max_time = 30.0)
    simulate(spec, shallow; max_time = 30.0)
    @test shallow.cumulative_cases > state.cumulative_cases
    @test shallow.cumulative_cases == deep.cumulative_cases
    @test isequal(
        [i.infection_time for i in individuals(shallow)],
        [i.infection_time for i in individuals(deep)]
    )
    @test count(is_infected, individuals(state)) < shallow.cumulative_cases
end

@testset "max_time ends the routed race at that time" begin
    n = 300
    adjacency = [[mod1(i + d, n) for d in (-2, -1, 1, 2)] for i in 1:n]
    route = RouteWindow(
        :ring; until = (:recovered,), kernel = Exponential(1.0),
        reach = adjacency
    )
    spec = ModelSpec(
        RoutedNetwork([route]);
        progression = [
            Transition(
                :recovered; from = :infection, delay = 3.0,
                terminal = true
            ),
        ]
    )
    full = simulate(spec; n_initial = 3, rng = StableRNG(8))
    cut = @test_logs simulate(spec; n_initial = 3, max_time = 5.0, rng = StableRNG(8))
    @test count(is_infected, individuals(cut)) < count(is_infected, individuals(full))
    @test is_extinct(full)
    @test !is_extinct(cut)
end

@testset "Chosen initial cases are infected whatever the risks" begin
    adjacency = [Int[] for _ in 1:6]
    process = NetworkProcess(
        adjacency, Exponential(1.0); introductions = IntroductionHazard(rate = 0.001, until = 50.0)
    )
    vaccine = MassVaccination(eligibility_time = -30.0, leaky_efficacy = 1.0)
    state = simulate(
        ModelSpec(
            process;
            progression = [Transition(:recovered; delay = 5.0, terminal = true)],
            interventions = [vaccine]
        );
        initial_cases = [1, 4], rng = StableRNG(1)
    )
    for id in (1, 4)
        ind = individuals(state)[id]
        @test is_infected(ind) && ind.infection_time == 0
        @test ind.state[:seeded]
    end
end

@testset "Chosen initial cases on a routed network and in the layers" begin
    n = 6
    reach = [Int[] for _ in 1:n]
    process = RoutedNetwork(
        [RouteWindow(:a; until = (:recovered,), kernel = Exponential(1.0), reach = reach)];
        introductions = IntroductionHazard(rate = 0.001, until = 50.0)
    )
    m = ModelSpec(
        process;
        progression = [Transition(:recovered; delay = 5.0, terminal = true)],
        interventions = [MassVaccination(eligibility_time = -30.0, leaky_efficacy = 1.0)]
    )
    state = simulate(m; initial_cases = [1, 4], rng = StableRNG(1))
    for id in (1, 4)
        ind = individuals(state)[id]
        @test is_infected(ind) && ind.infection_time == 0
        @test ind.state[:seeded]
    end
    @test findall(routed_network_infections(state, m).seeded) == [1, 4]

    nm = ModelSpec(
        NetworkProcess(reach, Exponential(1.0); introductions = IntroductionHazard(rate = 0.001, until = 50.0));
        progression = [Transition(:recovered; delay = 5.0, terminal = true)]
    )
    ndata = network_infections(simulate(nm; initial_cases = [2], rng = StableRNG(2)), nm)
    @test findall(ndata.seeded) == [2]
    @test_throws ArgumentError NetworkInfections(
        reach, fill(0.0, n), fill(0.0, n), fill(1.0, n), fill(true, n); seeded = [true]
    )
end

@testset "Network reinfection once susceptible again" begin
    prog = [
        Transition(:recovered; delay = 3.0, terminal = true),
        Transition(:susceptible_again; from = :recovered, delay = 0.1),
    ]
    adjacency = [[2, 3, 4, 5], [1], [1], [1], [1]]
    routed = RoutedNetwork(
        [
            RouteWindow(
                :only; until = (:recovered,), kernel = Exponential(1.0),
                reach = adjacency
            ),
        ]
    )
    for process in (NetworkProcess(adjacency, Exponential(1.0)), routed)
        n = sum(
            length(
                simulate(
                    ModelSpec(process; progression = prog);
                    initial_cases = [1], max_time = 100.0, rng = StableRNG(s)
                ).individuals[1].episodes
            ) for s in 1:20
        )
        @test n > 0
    end

    # Without a route back to susceptibility nobody is reinfected.
    sir = [Transition(:recovered; delay = 3.0, terminal = true)]
    state = simulate(
        ModelSpec(NetworkProcess(adjacency, Exponential(1.0)); progression = sir);
        initial_cases = [1], max_time = 100.0, rng = StableRNG(1)
    )
    @test all(isempty(ind.episodes) for ind in individuals(state))
end

@testset "a small outbreak in a large network allocates little per person" begin
    # Setting up a run over a fixed population must not build a table of the
    # whole population: memory per person stays at a few machine words.
    n = 200_000
    rng = StableRNG(1)
    adjacency = [Int[] for _ in 1:n]
    for i in 1:n, _ in 1:3
        j = rand(rng, 1:n)
        j == i && continue
        push!(adjacency[i], j)
        push!(adjacency[j], i)
    end
    model = ModelSpec(
        NetworkProcess(adjacency, Exponential(30.0));
        progression = [Transition(:recovered; from = :infection, delay = 7.0, terminal = true)]
    )
    run() = simulate(model; n_initial = 10, max_cases = 100, rng = StableRNG(2))
    run()
    @test (@allocated run()) / n < 12
end

@testset "initial cases are drawn uniformly without the whole population" begin
    draws = [EpiBranch._distinct_draw(StableRNG(s), 6, 2) for s in 1:60_000]
    @test all(d -> length(d) == 2 && allunique(d) && all(in(1:6), d), draws)
    # each of the 15 pairs should appear with probability 1/15
    pairs = [Tuple(sort(d)) for d in draws]
    freq = [count(==((i, j)), pairs) / length(pairs) for i in 1:6 for j in (i + 1):6]
    @test all(f -> abs(f - 1 / 15) < 0.006, freq)
    @test sort(EpiBranch._distinct_draw(StableRNG(1), 5, 5)) == 1:5
    @test isempty(EpiBranch._distinct_draw(StableRNG(1), 5, 0))
end

@testset "a contact due when the infectious window closes does not infect" begin
    star = vcat([collect(2:5)], [[1] for _ in 2:5])
    infected(s) = count(i -> isfinite(i.infection_time), s.individuals)
    run(prog; interventions = []) = infected(
        simulate(
            ModelSpec(
                NetworkProcess(star, (i, j) -> Dirac(2.0)); progression = prog,
                interventions, attributes = clinical_presentation(incubation_period = 0.0)
            );
            initial_cases = [1], rng = StableRNG(1)
        )
    )
    recovered(d) = Transition(:recovered; from = :infection, delay = d, terminal = true)
    @test run([recovered(2.0)]) == 1
    @test run([Transition(:isolated; from = :infection, delay = 2.0), recovered(5.0)]) == 1
    @test run([recovered(5.0)]; interventions = [Isolation(delay = 2.0, duration = Inf)]) == 1
    @test run([recovered(2.5)]) == 5
end

@testset "the likelihood of a simulated outbreak follows the simulator at a removal instant" begin
    # With whole-day contact intervals and removals, infections can fall on the
    # instant their infector is removed if the window is closed on the right.
    star = vcat([collect(2:5)], [[1] for _ in 2:5])
    contact = (i, j) -> DiscreteUniform(1, 3)
    function simulated(removal, seed)
        model = ModelSpec(
            NetworkProcess(star, contact);
            progression = [Transition(:recovered; from = :infection, delay = removal, terminal = true)],
            attributes = clinical_presentation(incubation_period = 0.0)
        )
        return model, network_infections(
                simulate(model; initial_cases = [1], rng = StableRNG(seed)), model
            )
    end
    # the same outbreak with leaf 2 infected at time 2.0
    function with_leaf_at_two(data, removal)
        infection = copy(data.infection_time)
        infectious = copy(data.infectious_time)
        closing = copy(data.removal_time)
        infection[2] = infectious[2] = 2.0
        closing[2] = 2.0 + removal
        return NetworkInfections(data.contacts, infection, infectious, closing, data.is_index)
    end

    for seed in 1:20
        model, data = simulated(2.0, seed)
        @test all(isfinite, filter(!isnan, data.infection_time)) &&
            !any(==(2.0), data.infection_time)
        @test isfinite(loglikelihood(data, model))
        @test loglikelihood(with_leaf_at_two(data, 2.0), model) == -Inf
    end

    infected_at_two = false
    for seed in 1:20
        model, data = simulated(2.5, seed)
        infected_at_two |= any(==(2.0), data.infection_time)
        @test isfinite(loglikelihood(data, model))
        @test isfinite(loglikelihood(with_leaf_at_two(data, 2.5), model))
    end
    @test infected_at_two
end

@testset "the likelihood of a simulated outbreak follows the simulator at the opening instant" begin
    # A whole-day contact interval that includes 0 lets a contact fall exactly
    # when its infector's window opens. The simulator accepts such a contact,
    # so the likelihood must count it too.
    star = vcat([collect(2:5)], [[1] for _ in 2:5])
    model = ModelSpec(
        NetworkProcess(star, (i, j) -> DiscreteUniform(0, 3));
        progression = [Transition(:recovered; from = :infection, delay = 2.5, terminal = true)],
        attributes = clinical_presentation(incubation_period = 0.0)
    )
    infected_at_opening = false
    for seed in 1:20
        data = network_infections(
            simulate(model; initial_cases = [1], rng = StableRNG(seed)), model
        )
        infected_at_opening |= any(==(0.0), data.infection_time[2:end])
        @test isfinite(loglikelihood(data, model))
    end
    @test infected_at_opening
end
