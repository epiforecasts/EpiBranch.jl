# Route windows: the unit that lets one case carry several transmission routes,
# each opening and closing on different states of its natural history.

# A model with its own simulation loop that names no contacts.
struct OwnLoopModel <: EpiBranch.TransmissionModel end
function EpiBranch.simulate_once(::OwnLoopModel, sim_opts::EpiBranch.SimOpts; layers...)
    return nothing
end

# Blocks every transmission out of one named infector, whatever the time: the
# smallest per-contact competing risk there is, and one an outside user could
# have written without touching the package.
struct BlockFrom <: EpiBranch.AbstractIntervention
    id::Int
end
function EpiBranch.competing_risk(b::BlockFrom, parent, contact, state)
    return parent.id == b.id ? Risk(block_probability = 1.0) : nothing
end
# Its block stands in for taking the infector out of circulation.
function EpiBranch.risk_applies(::BlockFrom, route)
    return EpiBranch.removed_by_interventions(route)
end

# Blocks every transmission into one named contact: a protection that belongs to
# the person, left at the default scope.
struct ProtectTo <: EpiBranch.AbstractIntervention
    id::Int
end
function EpiBranch.competing_risk(p::ProtectTo, parent, contact, state)
    return contact.id == p.id ? Risk(block_probability = 1.0) : nothing
end
# The protected contact is fixed at construction, so the block never lifts.
EpiBranch.standing_block(::ProtectTo) = true

# A custom route predicate can select a route independently of removal.
struct ProtectOnRoute <: EpiBranch.AbstractIntervention
    name::Symbol
end
EpiBranch.risk_applies(p::ProtectOnRoute, route) = route !== nothing && route.name == p.name
function EpiBranch.competing_risk(::ProtectOnRoute, parent, contact, state)
    return Risk(block_probability = 1.0)
end

# Traces every contact a case reaches at a fixed time per tracer, keeping the
# earliest, as `ContactTracing` records `:trace_time`.
struct TraceAtFixedTimes <: EpiBranch.AbstractIntervention
    times::Dict{Int, Float64}
end
EpiBranch.traces_contacts(::TraceAtFixedTimes) = true
function EpiBranch.trace_contacts!(tr::TraceAtFixedTimes, state, infector, contacts)
    for c in contacts
        c.state[:traced] = true
        c.state[:trace_time] = min(get(c.state, :trace_time, Inf), tr.times[infector.id])
    end
    return
end

# A per-contact risk with a constant block probability, of the shape a user
# writes: it thins the pair's contact process rather than scaling its kernel.
struct FlatBlock <: EpiBranch.AbstractIntervention
    p::Float64
end
function EpiBranch.competing_risk(b::FlatBlock, parent, contact, state)
    return parent === contact ? nothing : Risk(block_probability = b.p)
end
# The block reads nothing that changes, so a certain one never lifts.
EpiBranch.standing_block(::FlatBlock) = true

# Blocks every transmission by one named infector, regardless of route: unlike
# `BlockFrom`, `risk_applies` is left at the default so this also reaches the
# single-window shorthand, where there is no named route to require.
struct BlockFromIndividual <: EpiBranch.AbstractIntervention
    id::Int
end
function EpiBranch.competing_risk(b::BlockFromIndividual, parent, contact, state)
    return parent.id == b.id ? Risk(block_probability = 1.0) : nothing
end
EpiBranch.standing_block(::BlockFromIndividual) = true

# The same risk with its arguments typed, as the style guide asks for. The race
# has to find this method as readily as the untyped one above.
struct TypedBlock <: EpiBranch.AbstractIntervention
    p::Float64
end
function EpiBranch.competing_risk(
        b::TypedBlock, parent::Individual, contact::Individual,
        state::EpiBranch.SimulationState
    )
    return parent === contact ? nothing : Risk(block_probability = b.p)
end

# A certain block given as a function rather than a plain number: the value
# never actually varies, but the race cannot tell that without calling it
# again, so this is not eligible for the certain-block shortcut `FlatBlock(1.0)`
# is. It keeps exercising the ordinary redraw path where a test needs a block
# that always fires without the pair being dropped after the first one.
struct FunctionBlock <: EpiBranch.AbstractIntervention
    p::Float64
end
function EpiBranch.competing_risk(b::FunctionBlock, parent, contact, state)
    return parent === contact ? nothing : Risk(block_probability = (rng, p, c, st) -> b.p)
end

# A certain block with a fixed `release_time`: not permanent, since the pair
# keeps meeting again once it lifts and can still infect afterwards.
struct BlockUntil <: EpiBranch.AbstractIntervention
    until::Float64
end
function EpiBranch.competing_risk(b::BlockUntil, parent, contact, state)
    return parent === contact ? nothing :
        Risk(block_probability = 1.0, release_time = b.until)
end

# Wraps `ExposedContactRecorder`, flagging whether it was ever asked about a
# block, so a test can tell a block actually happened before trusting that
# the logged exposure is retracted once the same pair infects.
mutable struct ProbeExposedRecorder <: EpiBranch.ContactRecorder
    asked::Bool
end
ProbeExposedRecorder() = ProbeExposedRecorder(false)
function EpiBranch.records_contacts(r::ProbeExposedRecorder, parent, contact, state, t)
    r.asked = true
    return EpiBranch.records_contacts(EpiBranch.ExposedContactRecorder(), parent, contact, state, t)
end
function EpiBranch._retract_contact!(::ProbeExposedRecorder, parent, contact, state)
    return EpiBranch._retract_contact!(EpiBranch.ExposedContactRecorder(), parent, contact, state)
end

# A contact recorder that always wants a standing-blocked pair's draws kept,
# so a test can tell the race asked for one.
struct AlwaysRecord <: EpiBranch.ContactRecorder end
EpiBranch.records_contacts(::AlwaysRecord, parent, contact, state, t) = true

@testset "Route windows" begin
    @testset "construction and show" begin
        w = RouteWindow(
            :community; from = :infectious, until = (:recovered,),
            kernel = Exponential(3.0)
        )
        @test w.name === :community
        @test w.from === :infectious
        @test w.until == (:recovered,)
        @test w.reach === :community          # defaults to the route name
        @test w.contacts_from === :infection  # standing relationships by default
        @test !occursin("contacts_from", repr(w))
        f = RouteWindow(
            :funeral; from = :died, kernel = Exponential(1.0),
            contacts_from = :died
        )
        @test f.contacts_from === :died
        @test occursin("contacts_from=:died", repr(f))
        @test occursin("RouteWindow(:community", repr(w))
        @test occursin("from=:infectious", repr(w))

        # defaults: start derived from the progression, never censored, reach
        # follows the name
        d = RouteWindow(:household; removed_by_interventions = false, kernel = Exponential(1.0), reach = [[2], [1]])
        @test d.from === nothing
        @test occursin("from=nothing", repr(d))
        @test d.until == ()
        @test d.reach == [[2], [1]]

        # a route is removed by interventions unless it says otherwise
        @test EpiBranch.removed_by_interventions(w)
        @test !occursin("removed_by_interventions", repr(w))
        r = RouteWindow(:community; kernel = Exponential(1.0), removed_by_interventions = false)
        @test !EpiBranch.removed_by_interventions(r)
        @test occursin("removed_by_interventions=false", repr(r))
        @test !EpiBranch.removed_by_interventions(nothing)
    end

    @testset "traceability is a validated probability" begin
        # every contact is nameable unless the route says otherwise
        w = RouteWindow(:household; removed_by_interventions = false, kernel = Exponential(1.0))
        @test w.traceable === 1.0
        @test !occursin("traceable", repr(w))

        c = RouteWindow(:community; kernel = Exponential(1.0), traceable = 0.2)
        @test c.traceable === 0.2
        @test occursin("traceable=0.2", repr(c))

        # a Boolean is the all-or-nothing case, and integers are probabilities too
        @test RouteWindow(:a; kernel = nothing, traceable = false).traceable === 0.0
        @test RouteWindow(:a; kernel = nothing, traceable = true).traceable === 1.0
        @test RouteWindow(:a; kernel = nothing, traceable = 0).traceable === 0.0

        @test_throws ArgumentError RouteWindow(:a; kernel = nothing, traceable = -0.1)
        @test_throws ArgumentError RouteWindow(:a; kernel = nothing, traceable = 1.5)
        @test_throws ArgumentError RouteWindow(:a; kernel = nothing, traceable = NaN)
        # the positional form validates too, so no construction path skips it
        @test_throws ArgumentError RouteWindow(
            :a, nothing, (), nothing, :a, false,
            :infection, 2.0
        )
    end

    @testset "opening and closing read the state-time convention" begin
        ind = Individual(id = 1)
        ind.infection_time = 5.0
        ind.state[:infectious_time] = 7.0
        ind.state[:recovered_time] = 20.0
        ind.state[:died_time] = 14.0

        # from :infection opens at the infection time itself, even when the
        # individual has a later infectious time
        @test window_open(ind, RouteWindow(:c; from = :infection, kernel = nothing)) == 5.0
        # the default derives the start: infectious time when there is one...
        @test window_open(ind, RouteWindow(:c; kernel = nothing)) == 7.0
        # ...and the infection time when there is not
        no_latent = Individual(id = 2)
        no_latent.infection_time = 3.0
        @test window_open(no_latent, RouteWindow(:c; kernel = nothing)) == 3.0
        # any other state opens at that state's `<state>_time`
        @test window_open(ind, RouteWindow(:c; from = :infectious, kernel = nothing)) == 7.0
        # a state never reached never opens the route, so it contributes nothing
        @test window_open(ind, RouteWindow(:f; from = :buried, kernel = nothing)) == Inf

        # closing takes the earliest of the `until` states
        @test window_close(ind, RouteWindow(:c; until = (:recovered,), kernel = nothing)) ==
            20.0
        @test window_close(
            ind,
            RouteWindow(:c; until = (:recovered, :died), kernel = nothing)
        ) == 14.0
        # no `until` means the route is never censored
        @test window_close(ind, RouteWindow(:c; kernel = nothing)) == Inf
    end

    @testset "isolation reaches a window only through removed_by_interventions" begin
        ind = Individual(id = 1)
        set_isolated!(ind, 4.0; release_time = Inf)
        @test is_isolated(ind)
        @test isolation_time(ind) == 4.0
        # `:isolated_time` is left to a `Transition(:isolated, …)`, so a window
        # listing `:isolated` is not closed by the intervention, leaky or not
        @test !haskey(ind.state, :isolated_time)
        @test window_close(ind, RouteWindow(:c; until = (:isolated,), kernel = nothing)) ==
            Inf

        clear_isolated!(ind)
        @test !is_isolated(ind)
        @test isolation_time(ind) == Inf
    end

    @testset "isolation cuts a single route as it does a NetworkProcess" begin
        n = 300
        reach = [[mod1(i + d, n) for d in (-2, -1, 1, 2)] for i in 1:n]
        attrs = clinical_presentation(incubation_period = LogNormal(1.0, 0.3))
        prog = [Transition(:recovered; delay = 10.0, terminal = true)]
        iso = Isolation(delay = 0.0, duration = Inf)
        window = RouteWindow(
            :only; until = (:recovered,), kernel = Exponential(5.0), reach = reach
        )
        size(model, ivs) = simulate(
            ModelSpec(
                model; progression = prog, attributes = attrs, interventions = ivs
            ); initial_cases = [1], rng = Xoshiro(1)
        ).cumulative_cases
        @test size(RoutedNetwork([window]), []) > 100
        @test size(RoutedNetwork([window]), [iso]) < 20
        @test size(NetworkProcess(reach, Exponential(5.0)), [iso]) < 20
        kept = RouteWindow(
            :only; until = (:recovered,), removed_by_interventions = false,
            kernel = Exponential(5.0), reach = reach
        )
        @test size(RoutedNetwork([kept]), [iso]) > 100
    end

    @testset "removed_by_interventions can be turned off per route" begin
        # Two routes differing only in whether the interventions
        # remove them. That is how a control measure can cut
        # one route and leaving another: the household route survives isolation,
        # the community route does not.
        iso = Isolation(delay = Exponential(1.0), duration = Inf)
        ind = Individual(id = 1)
        ind.infection_time = 0.0
        ind.state[:recovered_time] = 10.0
        set_isolated!(ind, 3.0; release_time = Inf, key = EpiBranch.ISOLATION_STRETCHES_KEY)

        household = RouteWindow(:household; removed_by_interventions = false, until = (:recovered,), kernel = nothing)
        community = RouteWindow(
            :community;
            until = (:recovered,), removed_by_interventions = true, kernel = nothing
        )

        @test EpiBranch._route_close(ind, household, (iso,)) == 10.0   # not cut
        @test EpiBranch._route_close(ind, community, (iso,)) == 3.0    # cut at isolation

        # Leaky isolation removes no one, so even the opted-in route runs on.
        leaky = Isolation(
            delay = Exponential(1.0),
            post_isolation_transmission = 0.3, duration = Inf
        )
        @test EpiBranch._route_close(ind, community, (leaky,)) == 10.0

        # With no interventions composed, opting in changes nothing.
        @test EpiBranch._route_close(ind, community, ()) == 10.0

        # The public accessor gives the close the race uses once it is handed
        # the same interventions.
        @test window_close(ind, community, (iso,)) == 3.0
        @test window_close(ind, community) == 10.0
        @test window_close(ind, household, (iso,)) == 10.0
    end

    @testset "the race censors each route on its own window" begin
        # Node 1 is seeded at time 0 and reaches node 2 on a community route and
        # node 3 on a household route, each contact 5 days after infection. It
        # recovers at 10 and, with onset at 1 and immediate isolation, isolates
        # at 1.
        prog = [
            Transition(
                :recovered; from = :infection, delay = 10.0,
                terminal = true
            ),
        ]
        onsets = clinical_presentation(
            incubation_period = Dirac(1.0),
            prob_asymptomatic = 0.0
        )
        function infected_after(routes, interventions)
            rng = StableRNG(1)
            state = EpiBranch.new_state(
                BranchingProcess(Poisson(1.0), Exponential(1.0)),
                prog, onsets, rng
            )
            EpiBranch.add_individuals!(state, 3, interventions)
            race!(state, [1, 2, 3], rng; routes = routes, interventions = interventions)
            return [get(ind.state, :infected, false) for ind in individuals(state)]
        end
        edge(to) = (inf, st) -> inf == 1 &&
            !get(individuals(st)[to].state, :infected, false) ?
            ((to, Dirac(5.0)),) : ()

        community = RouteWindow(:community; until = (:recovered,), removed_by_interventions = true, kernel = Dirac(5.0))
        household = RouteWindow(:household; removed_by_interventions = false, until = (:recovered,), kernel = Dirac(5.0))
        routes = ((community, edge(2)), (household, edge(3)))
        isolate = [Isolation(delay = Dirac(0.0), duration = Inf)]

        @test infected_after(routes, AbstractIntervention[]) == [true, true, true]
        # isolation at 1 cuts the community contact at 5; the household one runs on
        @test infected_after(routes, isolate) == [true, false, true]

        # a route whose `from` state is never reached contributes no contacts
        funeral = RouteWindow(
            :funeral; from = :died, until = (:buried,),
            kernel = Dirac(5.0)
        )
        @test infected_after(
            ((funeral, edge(2)), (household, edge(3))),
            AbstractIntervention[]
        ) == [true, false, true]
    end

    @testset "OnRoutes narrows an intervention to only the named routes" begin
        # Both routes are removed by interventions here, so a bare isolation
        # closes both before either contact, due at 5. Wrapping it in
        # `OnRoutes` leaves every route it does not name running, the same
        # outcome the household route above gets by never opting in, but
        # chosen by the intervention instead of the window.
        prog = sir(10.0)
        onsets = clinical_presentation(
            incubation_period = Dirac(1.0), prob_asymptomatic = 0.0
        )
        function infected_after(interventions)
            rng = StableRNG(1)
            state = EpiBranch.new_state(
                BranchingProcess(Poisson(1.0), Exponential(1.0)),
                prog, onsets, rng
            )
            EpiBranch.add_individuals!(state, 3, interventions)
            edge(to) = (inf, st) -> inf == 1 &&
                !get(individuals(st)[to].state, :infected, false) ?
                ((to, Dirac(5.0)),) : ()
            routes = (
                (
                    RouteWindow(:community; until = (:recovered,), removed_by_interventions = true, kernel = Dirac(5.0)),
                    edge(2),
                ),
                (
                    RouteWindow(:household; until = (:recovered,), removed_by_interventions = true, kernel = Dirac(5.0)),
                    edge(3),
                ),
            )
            race!(
                state, [1, 2, 3], rng; routes, interventions
            )
            return [get(ind.state, :infected, false) for ind in individuals(state)]
        end
        isolate = Isolation(delay = Dirac(0.0), duration = Inf)
        @test infected_after([isolate]) == [true, false, false]
        @test infected_after([OnRoutes(isolate, (:community,))]) == [true, false, true]
    end

    @testset "wrappers forward the leak of the wrapped removal" begin
        iso = Isolation(
            delay = Exponential(1.0), duration = Inf,
            post_isolation_transmission = 0.5
        )
        for wrapped in (
                CapacityConstrained(iso; budget_per_period = 1.0),
                Scheduled(iso; start_time = 0.0),
            )
            @test EpiBranch.removal_block_probability(wrapped) ==
                EpiBranch.removal_block_probability(iso) == 0.5
            @test EpiBranch.removal_gap_host_times(wrapped) ==
                EpiBranch.removal_gap_host_times(iso)
            @test !isempty(EpiBranch.removal_gap_host_times(wrapped))
        end
        # A stretch has no route, so `OnRoutes` keeps them out of the record.
        @test isempty(EpiBranch.removal_gap_host_times(OnRoutes(iso, (:household,))))
    end

    @testset "the race traces a settled case's contacts" begin
        # Node 1 infects node 2 on a household route at 5; node 2 infects node 3
        # half a day later on a community route. Every case has onset one day
        # after infection and isolates at onset, so node 2 would isolate at 6,
        # too late to stop the contact at 5.5. Tracing node 1's contacts at its
        # isolation (time 1) quarantines node 2 before it is infected, which
        # closes node 2's community window and spares node 3.
        prog = [
            Transition(:onset; from = :infection, delay = 1.0),
            Transition(:recovered; from = :infection, delay = 20.0, terminal = true),
        ]
        function race(interventions; contacts = nothing)
            rng = StableRNG(1)
            state = EpiBranch.new_state(
                BranchingProcess(Poisson(1.0), Exponential(1.0)),
                prog, EpiBranch.NoAttributes(), rng
            )
            EpiBranch.add_individuals!(state, 3, interventions)
            function edge(from, to, t)
                (inf, st) -> inf == from &&
                    !get(individuals(st)[to].state, :infected, false) ?
                    ((to, Dirac(t)),) : ()
            end
            routes = (
                (
                    RouteWindow(:household; removed_by_interventions = false, until = (:recovered,), kernel = Dirac(5.0)),
                    edge(1, 2, 5.0),
                ),
                (
                    RouteWindow(:community; until = (:recovered,), removed_by_interventions = true, kernel = Dirac(0.5)),
                    edge(2, 3, 0.5),
                ),
            )
            race!(
                state, [1, 2, 3], rng; routes, interventions,
                contacts
            )
            return state
        end
        infected(state) = [get(ind.state, :infected, false) for ind in individuals(state)]
        iso = Isolation(delay = Dirac(0.0), duration = Inf)
        ct = ContactTracing(
            probability = 1.0, delay = Dirac(0.0),
            action = Quarantine(duration = Inf)
        )
        node1_contacts = (inf, st) -> inf == 1 ? (2,) : ()

        @test infected(race([iso])) == [true, true, true]
        traced = race([iso, ct]; contacts = node1_contacts)
        @test infected(traced) == [true, true, false]
        @test is_quarantined(individuals(traced)[2])
        # with no contacts supplied there is nothing to trace along
        @test infected(race([iso, ct])) == [true, true, true]

        # A model with its own simulation loop names no contacts unless it says so.
        @test !EpiBranch.supplies_contacts(OwnLoopModel())
        @test EpiBranch.supplies_contacts(
            HomogeneousProcess(transmission_rate = 1.0, population_size = 10)
        )
    end

    @testset "a per-contact risk thins the pair's hazard" begin
        # Two members, one infectious from time 0 for two days, meeting at an
        # Exponential(1) contact interval. A multiplier m on that pair — a
        # susceptibility, an intervention's block of 1 - m, or both — scales the
        # hazard, so the other member is infected with probability 1 - exp(-2m).
        # Halving the transmission probability instead would give 0.43 at
        # m = 0.5, where thinning the hazard gives 0.63.
        function secondary(kernel, sus, ivs, period, seed)
            prog = [
                Transition(
                    :recovered; from = :infection, delay = period,
                    terminal = true
                ),
            ]
            rng = StableRNG(seed)
            state = EpiBranch.new_state(
                BranchingProcess(Poisson(1.0), Exponential(1.0)),
                prog, transmission_traits(susceptibility = sus), rng
            )
            EpiBranch.add_individuals!(state, 2, ivs)
            race!(
                state, [1, 2], rng; from = :infection,
                until = (:recovered,), interventions = ivs,
                targets = (inf, st) -> inf == 1 && !is_infected(individuals(st)[2]) ?
                    ((2, kernel),) : ()
            )
            return is_infected(individuals(state)[2])
        end
        function share(kernel, sus, ivs = AbstractIntervention[]; period = 2.0)
            count(secondary(kernel, sus, ivs, period, seed) for seed in 1:4000) / 4000
        end

        # A schedule is evaluated at the proposed contact time, even if the
        # most recent accepted infection is the seed at time zero.
        @test !secondary(
            Dirac(10.0), 1.0,
            [Scheduled(FlatBlock(1.0); start_time = 5.0)], 20.0, 1
        )
        @test secondary(
            Dirac(10.0), 1.0,
            [Scheduled(FlatBlock(1.0); end_time = 5.0)], 20.0, 1
        )

        # A schedule-gated block of 1 still looks certain at the moment it
        # fires, but its schedule can end and hand the pair back, so it must
        # not be read as standing the way an unscheduled `FlatBlock(1.0)` is:
        # some contacts still get through once the block lapses, where an
        # unscheduled certain block lets none through at all.
        @test share(
            Exponential(1.0), 1.0,
            [Scheduled(FlatBlock(1.0); end_time = 1.0)]; period = 20.0
        ) > 0.5
        @test share(Exponential(1.0), 1.0, [FlatBlock(1.0)]; period = 20.0) == 0.0

        # The trait folds into the contact-interval draw.
        @test isapprox(share(Exponential(1.0), 1.0), 1 - exp(-2.0); atol = 0.025)
        for m in (0.5, 0.25)
            @test isapprox(share(Exponential(1.0), m), 1 - exp(-2m); atol = 0.025)
        end
        @test share(Exponential(1.0), 0.5) > 0.5 * (1 - exp(-2.0)) + 0.03
        # An intervention's risk is resolved contact by contact instead, and the
        # pair goes on meeting after a blocked one, which thins the same hazard
        # by the same factor. The two compose: half of a half is a quarter.
        @test isapprox(
            share(Exponential(1.0), 1.0, [FlatBlock(0.5)]), 1 - exp(-1.0);
            atol = 0.025
        )
        @test isapprox(
            share(Exponential(1.0), 0.5, [FlatBlock(0.5)]), 1 - exp(-0.5);
            atol = 0.025
        )
        # A risk written with typed arguments is found and applied the same way.
        @test isapprox(
            share(Exponential(1.0), 1.0, [TypedBlock(0.5)]), 1 - exp(-1.0);
            atol = 0.025
        )

        # A small multiplier puts the contact far out in the tail of the kernel's
        # survival, where a linear argument loses it: subtracting from 1 rounds to
        # 1, and `U^(1/m)` underflows to 0 below about 1e-324. Both are taken in
        # logs instead. Ten and a hundred days of an Exponential(0.1) contact
        # interval, at a rate of 10, so transmission is nearly certain, or two in
        # three — never 0.84, 0.51 or 0.31.
        @test isapprox(
            share(Exponential(0.1), 0.05; period = 10.0), 1 - exp(-5.0);
            atol = 0.02
        )
        @test isapprox(
            share(Exponential(0.1), 1.0, [FlatBlock(0.99)]; period = 10.0),
            1 - exp(-1.0); atol = 0.025
        )
        @test isapprox(
            share(Exponential(0.1), 0.001; period = 100.0), 1 - exp(-1.0);
            atol = 0.025
        )
        @test isapprox(
            share(Exponential(0.1), 1.0, [FlatBlock(0.999)]; period = 100.0),
            1 - exp(-1.0); atol = 0.025
        )

        # A kernel whose own inverse survival is only defined over part of the
        # unit interval — `Gamma` below shape 1, whose inverse raises a
        # `DomainError` on a small enough probability — is drawn from in logs for
        # the same reason, so a small multiplier runs rather than throwing.
        scaled_law(kernel, m, period) = 1 - ccdf(kernel, period)^m
        for (kernel, m) in ((Gamma(0.3, 2.0), 0.01), (Gamma(0.7, 1.0), 0.005))
            @test isapprox(
                share(kernel, m; period = 6.0), scaled_law(kernel, m, 6.0);
                atol = 0.025
            )
        end
        @test isapprox(
            share(Gamma(0.3, 2.0), 1.0, [FlatBlock(0.99)]; period = 6.0),
            scaled_law(Gamma(0.3, 2.0), 0.01, 6.0); atol = 0.025
        )

        # A kernel with no inverse survival of its own falls back on one that
        # rebuilds the argument in linear space and hands back the top of the
        # support, losing contacts that are still inside the window: the same law
        # would then give different answers written as `Rayleigh(1)` or as
        # `Weibull(2, sqrt(2))`. Inverting the kernel's own log-survival instead
        # keeps them together, and covers a mixture, a truncated and a shifted
        # distribution too.
        @test isapprox(
            share(Rayleigh(1.0), 0.005; period = 20.0),
            share(Weibull(2.0, sqrt(2)), 0.005; period = 20.0); atol = 0.025
        )
        fallbacks = (
            (Rayleigh(1.0), 20.0, 0.005), (Rayleigh(1.0), 20.0, 0.05),
            (1.0 + Exponential(1.0), 100.0, 0.01),
            (MixtureModel([Exponential(1.0), Exponential(5.0)]), 100.0, 0.01),
            (truncated(Exponential(1.0), 0.0, 5.0), 20.0, 0.05),
        )
        for (kernel, period, m) in fallbacks
            @test isapprox(
                share(kernel, m; period), scaled_law(kernel, m, period);
                atol = 0.025
            )
        end
        # and through the blocked-contact continuation, which inverts the same
        # survival from the time of the contact it blocked
        for (kernel, period, m) in fallbacks[1:(end - 1)]
            @test isapprox(
                share(kernel, 1.0, [FlatBlock(1 - m)]; period),
                scaled_law(kernel, m, period); atol = 0.03
            )
        end
        # Rejection sampling cannot enumerate infinitely many contacts before
        # a bounded continuous kernel reaches the end of its support.
        @test_throws ArgumentError share(
            truncated(Exponential(1.0), 0.0, 5.0),
            1.0, [FlatBlock(0.95)]; period = 20.0
        )
        @test share(Uniform(1.5, 1.9), 0.5) == 1.0
        # A block probability of 1 is certain and does not fade, so the race
        # drops the pair after the first block instead of asking the kernel
        # again, which is what spares this pair, and the unbounded window
        # below, the rejection-continuation guard the leaky case above hits.
        @test share(Uniform(0.1, 0.5), 1.0, [FlatBlock(1.0)]) == 0.0
        @test share(Exponential(1.0), 1.0, [FlatBlock(1.0)]; period = Inf) == 0.0
        # A degenerate contact interval is the exception: it offers one contact
        # and no more, which a multiplier leaves alone and a risk blocks.
        @test share(Dirac(1.0), 0.5) == 1.0
        @test isapprox(share(Dirac(1.0), 1.0, [FlatBlock(0.5)]), 0.5; atol = 0.025)

        # A multiplier of zero never transmits, and draws nothing.
        @test share(Exponential(1.0), 0.0) == 0.0
    end

    @testset "the race resolves competing risks on each proposal" begin
        # Nodes 1 and 2 are both seeded at time 0 and both reach node 3: node 1
        # at time 2, node 2 at time 5. Unblocked, the earlier proposal wins.
        prog = sir(20.0)
        function race(interventions; attributes = EpiBranch.NoAttributes())
            rng = StableRNG(1)
            state = EpiBranch.new_state(
                BranchingProcess(Poisson(1.0), Exponential(1.0)),
                prog, attributes, rng
            )
            EpiBranch.add_individuals!(state, 3, interventions)
            targets = function (inf, st)
                (inf == 3 || get(individuals(st)[3].state, :infected, false)) && return ()
                return ((3, Dirac(inf == 1 ? 2.0 : 5.0)),)
            end
            race!(
                state, [1, 2, 3], rng; seed = (1, 2), targets,
                from = :infection, until = (:recovered,), interventions
            )
            return state
        end

        plain = race(AbstractIntervention[])
        @test individuals(plain)[3].parent_id == 1
        @test individuals(plain)[3].infection_time == 2.0

        # Blocking node 1's contact costs node 3 that transmission and nothing
        # else: the contact interval here is degenerate, so the pair has no
        # further contact to offer, and node 2 infects node 3 at 5 instead.
        blocked = race([BlockFrom(1)])
        @test is_infected(individuals(blocked)[3])
        @test individuals(blocked)[3].parent_id == 2
        @test individuals(blocked)[3].infection_time == 5.0

        # A susceptibility of 0 blocks every proposal, so node 3 is never reached.
        immune = race(
            AbstractIntervention[];
            attributes = transmission_traits(susceptibility = 0.0)
        )
        @test !is_infected(individuals(immune)[3])

        # A risk reads the exposure from the contact's `infection_time`
        # (`ProtectFromExposure`, a helper shared in
        # test/testutils/protect_from_exposure.jl), which
        # holds the proposed time while the risks are resolved. Protection from
        # time 3 lets the proposal at 2 through; protection from time 1 blocks
        # both, and a blocked contact's `infection_time` is left as it was.
        late = race([ProtectFromExposure(3.0)])
        @test individuals(late)[3].parent_id == 1
        @test individuals(late)[3].infection_time == 2.0
        early = race([ProtectFromExposure(1.0)])
        @test !is_infected(individuals(early)[3])
        @test isnan(individuals(early)[3].infection_time)

        # Traits at their defaults contribute no risk, draw nothing from the rng,
        # and leave the race stream exactly as it was.
        neutral = race(
            AbstractIntervention[];
            attributes = transmission_traits(susceptibility = 1.0, infectiousness = 1.0)
        )
        @test individuals(neutral)[3].parent_id == 1
        @test individuals(neutral)[3].infection_time == 2.0
    end

    @testset "an intervention's risks reach only the routes it can cut" begin
        # Node 1 is seeded at 0 and reaches node 2 on a community route and node
        # 3 on a household route, each at 5. An intervention whose block stands in
        # for removing node 1 takes out the community contact; the household
        # route never opted into intervention removal, so it runs on.
        prog = sir(10.0)
        function infected_after(interventions)
            rng = StableRNG(1)
            state = EpiBranch.new_state(
                BranchingProcess(Poisson(1.0), Exponential(1.0)),
                prog, EpiBranch.NoAttributes(), rng
            )
            EpiBranch.add_individuals!(state, 3, interventions)
            edge(to) = (inf, st) -> inf == 1 &&
                !get(individuals(st)[to].state, :infected, false) ?
                ((to, Dirac(5.0)),) : ()
            routes = (
                (
                    RouteWindow(:community; until = (:recovered,), removed_by_interventions = true, kernel = Dirac(5.0)),
                    edge(2),
                ),
                (
                    RouteWindow(:household; removed_by_interventions = false, until = (:recovered,), kernel = Dirac(5.0)),
                    edge(3),
                ),
            )
            race!(
                state, [1, 2, 3], rng; routes, interventions,
                contacts = (inf, st) -> inf == 1 ? (2, 3) : ()
            )
            return [get(ind.state, :infected, false) for ind in individuals(state)]
        end
        @test infected_after(AbstractIntervention[]) == [true, true, true]
        @test infected_after([BlockFrom(1)]) == [true, false, true]
        @test infected_after([EpiBranch.Scheduled(BlockFrom(1); start_time = 0.0)]) ==
            [true, false, true]
        # A protection scoped to every route applies on the household route too.
        @test EpiBranch.risk_applies(ProtectTo(3), nothing)
        @test infected_after([ProtectTo(3)]) == [true, true, false]
        @test infected_after([ProtectTo(2)]) == [true, false, true]
        @test infected_after([ProtectOnRoute(:household)]) == [true, true, false]
        @test infected_after(
            [
                Scheduled(
                    Scheduled(
                        ProtectOnRoute(:community);
                        start_time = 0.0
                    ); start_time = 0.0
                ),
            ]
        ) == [true, false, true]
        @test !EpiBranch.risk_applies(ProtectOnRoute(:household), nothing)
        # Isolation and quarantine follow whether the route is removed by interventions; a vaccine,
        # including its effect on onward transmission, does not.
        for route in (
                nothing, RouteWindow(:household; removed_by_interventions = false, until = (:recovered,), kernel = Dirac(1.0)),
                RouteWindow(:community; removed_by_interventions = true, kernel = Dirac(1.0)),
            )
            removes = EpiBranch.removed_by_interventions(route)
            @test EpiBranch.risk_applies(Isolation(delay = Dirac(1.0), duration = Inf), route) ==
                removes
            @test EpiBranch.risk_applies(
                ContactTracing(
                    probability = 1.0,
                    delay = Dirac(1.0), action = Quarantine(duration = Inf)
                ),
                route
            ) == removes
            @test EpiBranch.risk_applies(
                RingVaccination(leaky_efficacy = 1.0, infectiousness_efficacy = 1.0), route
            )
            @test EpiBranch.risk_applies(
                MassVaccination(leaky_efficacy = 1.0, eligibility_time = 0.0), route
            )
        end
    end

    @testset "the race takes routes or the shorthand, not both" begin
        state = EpiBranch.new_state(
            BranchingProcess(Poisson(1.0), Exponential(1.0)),
            AbstractClinicalTransition[], nothing, StableRNG(1)
        )
        seed! = (best, members, r) -> nothing
        w = RouteWindow(:c; until = (:recovered,), kernel = Dirac(1.0))
        targets = (inf, st) -> ()
        @test_throws ArgumentError EpiBranch._sellke_race!(
            state, Int[], StableRNG(1);
            seed!, routes = ((w, targets),), until = (:recovered,)
        )
        @test_throws ArgumentError EpiBranch._sellke_race!(
            state, Int[], StableRNG(1);
            seed!, routes = ((w, targets),), targets
        )
        @test_throws ArgumentError EpiBranch._sellke_race!(
            state, Int[], StableRNG(1);
            seed!
        )
    end
end

@testset "Community introductions respect susceptibility" begin
    for source in (0.5, Gamma(2.0, 3.0))
        @test EpiBranch._ext_draw(StableRNG(7), source, 1, 1.0) ==
            rand(StableRNG(7), EpiBranch._ext_survival(source))
        rng = StableRNG(7)
        @test EpiBranch._ext_draw(rng, source, 1, 0.0) == Inf
        @test rand(rng) == rand(StableRNG(7))
    end
    # Scaling a constant hazard by susceptibility scales its mean waiting time.
    draws = [EpiBranch._ext_draw(StableRNG(seed), 0.5, 1, 0.25) for seed in 1:4000]
    @test isapprox(sum(draws) / length(draws), 8.0; rtol = 0.04)
end

@testset "A withdrawn edge cannot offer another contact after a block" begin
    rng = StableRNG(11)
    prog = sir(100.0)
    state = EpiBranch.new_state(
        BranchingProcess(Poisson(1.0), Exponential(1.0)),
        prog, NoAttributes(), rng
    )
    # A function-valued block, which the race cannot drop the pair for on
    # sight, so this still exercises the ask-again path.
    interventions = [FunctionBlock(1.0)]
    EpiBranch.add_individuals!(state, 2, interventions)
    enquiries = Ref(0)
    targets = function (inf, st)
        enquiries[] += 1
        # The edge is available for the original proposal, then withdrawn.
        return enquiries[] == 1 ? ((2, Exponential(1.0)),) : ()
    end
    race!(
        state, [1, 2], rng; targets,
        from = :infection, until = (:recovered,), interventions
    )
    @test !is_infected(individuals(state)[2])
    @test enquiries[] == 2
end

@testset "A certain block drops the pair without asking again" begin
    # Same setup as above, but the block is a plain number: certain and not
    # subject to change later, so the race stops proposing for the pair after
    # the first block instead of asking the model for the edge again.
    rng = StableRNG(11)
    prog = sir(100.0)
    state = EpiBranch.new_state(
        BranchingProcess(Poisson(1.0), Exponential(1.0)),
        prog, NoAttributes(), rng
    )
    interventions = [FlatBlock(1.0)]
    EpiBranch.add_individuals!(state, 2, interventions)
    enquiries = Ref(0)
    targets = function (inf, st)
        enquiries[] += 1
        return ((2, Exponential(1.0)),)
    end
    race!(
        state, [1, 2], rng; targets,
        from = :infection, until = (:recovered,), interventions
    )
    @test !is_infected(individuals(state)[2])
    @test enquiries[] == 1
end

@testset "Unbounded blocked introductions stop without asking again" begin
    # `ProtectTo(1)` is a certain, non-fading block, so the community
    # introduction is dropped after the first block rather than redrawing
    # towards a window that never closes, so the rejection-continuation guard is
    # never reached.
    rng = StableRNG(1)
    state = EpiBranch.new_state(
        BranchingProcess(Poisson(0.0), Exponential(1.0)),
        AbstractClinicalTransition[], NoAttributes(), rng
    )
    interventions = [ProtectTo(1)]
    EpiBranch.add_individuals!(state, 1, interventions)
    @test EpiBranch._sellke_race!(
        state, [1], rng;
        from = :infection, until = (), interventions,
        introduction = (Exponential(1.0), Inf), targets = (i, st) -> (),
        seed! = (best, members, r) -> (best[1] = 1.0)
    )
    @test !is_infected(only(individuals(state)))
end

@testset "ExposedContactRecorder does not log a blocked community introduction" begin
    # A community introduction proposes the person as their own infector
    # (`source === ind`), standing in for a source outside the population; a
    # block on it is not an exposure between two people and must not appear
    # as a self-pair.
    rng = StableRNG(1)
    state = EpiBranch.new_state(
        BranchingProcess(Poisson(0.0), Exponential(1.0)),
        AbstractClinicalTransition[], NoAttributes(), rng
    )
    interventions = [ProtectTo(1)]
    EpiBranch.add_individuals!(state, 1, interventions)
    @test EpiBranch._sellke_race!(
        state, [1], rng;
        from = :infection, until = (), interventions,
        introduction = (Exponential(1.0), Inf), targets = (i, st) -> (),
        seed! = (best, members, r) -> (best[1] = 1.0),
        recorder = EpiBranch.ExposedContactRecorder()
    )
    @test !is_infected(only(individuals(state)))
    @test !haskey(state.scratch, EpiBranch.EXPOSED_CONTACTS_KEY)
end

@testset "A recorder keeps drawing a standing-blocked pair" begin
    # Same setup as "A certain block drops the pair without asking again", but
    # a recorder that wants the stream is attached: the race keeps asking the
    # model for the edge, exactly as it does for a block that is not certain,
    # instead of dropping the pair after the first block.
    rng = StableRNG(11)
    prog = sir(100.0)
    state = EpiBranch.new_state(
        BranchingProcess(Poisson(1.0), Exponential(1.0)),
        prog, NoAttributes(), rng
    )
    interventions = [FlatBlock(1.0)]
    EpiBranch.add_individuals!(state, 2, interventions)
    enquiries = Ref(0)
    targets = function (inf, st)
        enquiries[] += 1
        return ((2, Exponential(1.0)),)
    end
    race!(
        state, [1, 2], rng; targets,
        from = :infection, until = (:recovered,), interventions,
        recorder = AlwaysRecord()
    )
    @test !is_infected(individuals(state)[2])
    @test enquiries[] >= 2
end

@testset "A recorder cannot resurrect an unbounded window" begin
    # Resuming the draws puts the pair back under the rejection-continuation
    # guard, so a recorder does not let a model whose window never closes run
    # where it would otherwise have been refused.
    rng = StableRNG(1)
    state = EpiBranch.new_state(
        BranchingProcess(Poisson(0.0), Exponential(1.0)),
        AbstractClinicalTransition[], NoAttributes(), rng
    )
    interventions = [ProtectTo(1)]
    EpiBranch.add_individuals!(state, 1, interventions)
    @test_throws ArgumentError EpiBranch._sellke_race!(
        state, [1], rng;
        from = :infection, until = (), interventions,
        introduction = (Exponential(1.0), Inf), targets = (i, st) -> (),
        seed! = (best, members, r) -> (best[1] = 1.0),
        recorder = AlwaysRecord()
    )
end

@testset "ExposedContactRecorder logs a permanently blocked pair" begin
    rng = StableRNG(11)
    prog = sir(100.0)
    state = EpiBranch.new_state(
        BranchingProcess(Poisson(1.0), Exponential(1.0)),
        prog, NoAttributes(), rng
    )
    interventions = [FlatBlock(1.0)]
    EpiBranch.add_individuals!(state, 2, interventions)
    targets = (inf, st) -> ((2, Exponential(1.0)),)
    race!(
        state, [1, 2], rng; targets,
        from = :infection, until = (:recovered,), interventions,
        recorder = EpiBranch.ExposedContactRecorder()
    )
    @test !is_infected(individuals(state)[2])
    log = state.scratch[EpiBranch.EXPOSED_CONTACTS_KEY]
    @test length(log.events) == 1
    from_id, to_id, t, generation = only(log.events)
    @test (from_id, to_id) == (1, 2)
    @test 0.0 <= t <= 100.0
    @test generation == individuals(state)[1].generation + 1
end

@testset "ExposedContactRecorder captures the generation of an escaped exposure" begin
    # 1 infects 2 (generation 1), and 2's attempt on 3 is blocked: the escaped
    # exposure should carry generation 2, the generation 3 would have had
    # without the block, rather than the default 0 of someone never infected.
    rng = StableRNG(11)
    prog = sir(100.0)
    state = EpiBranch.new_state(
        BranchingProcess(Poisson(1.0), Exponential(1.0)),
        prog, NoAttributes(), rng
    )
    interventions = [BlockFromIndividual(2)]
    EpiBranch.add_individuals!(state, 3, interventions)
    targets = function (inf, st)
        inf == 1 && return ((2, Exponential(1.0)),)
        inf == 2 && return ((3, Exponential(1.0)),)
        return ()
    end
    race!(
        state, [1, 2, 3], rng; targets,
        from = :infection, until = (:recovered,), interventions,
        recorder = EpiBranch.ExposedContactRecorder()
    )
    @test is_infected(individuals(state)[2])
    @test individuals(state)[2].generation == 1
    @test !is_infected(individuals(state)[3])
    log = state.scratch[EpiBranch.EXPOSED_CONTACTS_KEY]
    @test length(log.events) == 1
    from_id, to_id, t, generation = only(log.events)
    @test (from_id, to_id) == (2, 3)
    @test generation == 2
end

@testset "ExposedContactRecorder logs a block that is not permanent, once" begin
    # The block is function-valued, so the race cannot drop the pair for it
    # on sight (unlike `FlatBlock`) and keeps redrawing until the short window
    # closes. Previously no recorder was ever asked about such a block; now
    # it is logged exactly as a permanent one is, and kept only once, since
    # every later block is the same pair escaping the same infector.
    rng = StableRNG(11)
    prog = sir(5.0)
    state = EpiBranch.new_state(
        BranchingProcess(Poisson(1.0), Exponential(1.0)),
        prog, NoAttributes(), rng
    )
    interventions = [FunctionBlock(1.0)]
    EpiBranch.add_individuals!(state, 2, interventions)
    targets = (inf, st) -> ((2, Exponential(1.0)),)
    race!(
        state, [1, 2], rng; targets,
        from = :infection, until = (:recovered,), interventions,
        recorder = EpiBranch.ExposedContactRecorder()
    )
    @test !is_infected(individuals(state)[2])
    log = state.scratch[EpiBranch.EXPOSED_CONTACTS_KEY]
    @test length(log.events) == 1
    @test log.events[1][1:2] == (1, 2)
end

@testset "ExposedContactRecorder drops a pair that later infects" begin
    # `BlockUntil`'s block lifts at t=5, so a pair it blocks early can still
    # meet again and infect once the race draws a contact time past that. A
    # block that was not this pair's last outcome must not stay logged as an
    # escaped exposure once the pair does infect.
    exercised = 0
    for seed in 1:100
        rng = StableRNG(seed)
        prog = sir(20.0)
        state = EpiBranch.new_state(
            BranchingProcess(Poisson(1.0), Exponential(1.0)),
            prog, NoAttributes(), rng
        )
        interventions = [BlockUntil(5.0)]
        EpiBranch.add_individuals!(state, 2, interventions)
        targets = (inf, st) -> inf == 1 ? ((2, Exponential(1.0)),) : ()
        recorder = ProbeExposedRecorder()
        race!(
            state, [1, 2], rng; targets,
            from = :infection, until = (:recovered,), interventions,
            recorder
        )
        is_infected(individuals(state)[2]) && recorder.asked || continue
        exercised += 1
        log = get(state.scratch, EpiBranch.EXPOSED_CONTACTS_KEY, nothing)
        @test log === nothing || (1, 2) ∉ log.pairs
    end
    # A seed range in which the pair is never both blocked and later infected
    # would pass vacuously; this confirms that case was actually exercised.
    @test exercised > 0
end
@testset "Absent and empty kernel watches preserve the race stream" begin
    function fixed_race(seed; declarations...)
        rng = StableRNG(seed)
        progression = [
            Transition(:recovered; from = :infection, delay = 5.0, terminal = true),
        ]
        state = EpiBranch.new_state(
            BranchingProcess(Poisson(0.0)), progression, NoAttributes(), rng
        )
        EpiBranch.add_individuals!(state, 20, ())
        targets = (i, st) -> (
            (j, Exponential(3.0)) for j in 1:20 if j != i && !is_infected(individuals(st)[j])
        )
        extinct = EpiBranch._sellke_race!(
            state, collect(1:20), rng; targets, from = :infection,
            until = (:recovered,), seed! = (best, _, _) -> (best[1] = 0.0),
            contacts = (i, st) -> [j for j in 1:20 if j != i],
            declarations...
        )
        # Finishing an empty action pass still finalises accepted infections.
        @test all(i -> !is_infected(i) || EpiBranch.is_settled(state, i), individuals(state))
        return (
            extinct,
            [
                (i.parent_id, i.infection_time, i.generation, Dict(i.state))
                    for i in individuals(state)
            ],
            rand(rng, UInt64),
        )
    end
    for seed in 1:10
        absent = fixed_race(seed)
        @test isequal(absent, fixed_race(seed; watches = ((),), projections = (nothing,)))
        @test isequal(absent, fixed_race(seed; watches = ((),)))
        @test isequal(absent, fixed_race(seed; projections = (nothing,)))
    end
    @test_throws ArgumentError fixed_race(1; watches = ())
    @test_throws ArgumentError fixed_race(1; projections = ())
end

@testset "Offspring history survives scheduling-buffer reuse" begin
    function offspring_history(state)
        return (
            state.cumulative_cases, state.current_generation,
            state.max_infection_time, state.extinct,
            [
                (
                    i.id, i.parent_id, i.generation, i.chain_id, i.infection_time,
                    copy(i.secondary_case_ids), Dict(i.state),
                ) for i in individuals(state)
            ],
        )
    end
    model = ModelSpec(
        BranchingProcess(
            (
                Infectiousness(Poisson(1.4); kernel = Exponential(0.5), until = (:recovered,)),
                Infectiousness(Poisson(0.5); kernel = Exponential(3.0)),
            ); population_size = 200
        );
        attributes = clinical_presentation(incubation_period = Exponential(1.0)),
        progression = [Transition(:recovered; delay = 2.0, terminal = true)],
        interventions = [
            Isolation(delay = Exponential(1.0), duration = Inf),
            ContactTracing(
                probability = 0.8, delay = Exponential(1.0),
                action = Quarantine(duration = Inf)
            ),
        ]
    )
    for seed in 1:6, limits in (
                (; max_cases = 60), (; max_cases = 60, max_time = 3.0),
                (; max_cases = 60, max_generations = 4),
            )
        rng = StableRNG(seed)
        state = simulate(model; rng, limits...)
        expected = offspring_history(state)
        next_draw = rand(rng, UInt64)
        # A larger run overwrites recycled scheduling storage while the earlier
        # outbreak remains available to its caller.
        simulate(BranchingProcess(Poisson(1.5)); max_cases = 1000, rng = Xoshiro(3))
        replay_rng = StableRNG(seed)
        replay = simulate(model; rng = replay_rng, limits...)
        @test isequal(offspring_history(state), expected)
        @test isequal(offspring_history(replay), expected)
        @test rand(replay_rng, UInt64) == next_draw
    end
end

@testset "Infinite offspring times leave no scheduled infection" begin
    model = BranchingProcess(Poisson(5.0), Dirac(Inf))
    state = simulate(model; max_cases = 10, rng = StableRNG(7))
    @test state.cumulative_cases == 1
    @test length(individuals(state)) == 1
    @test state.extinct
end

# An offspring law written from outside the package, so that each window's
# `_Offspring` is parameterised on its own concrete `Infectiousness` type
# rather than sharing one, as `MultiTypeOffspring`'s per-type laws do.
struct FixedDayOffspring
    day::Int
end
(d::FixedDayOffspring)(rng, ind) = rand(rng, Poisson(0.5))

@testset "A route of another type among many does not box the per-case loop" begin
    # `_sellke_race!` settles every case by looping over its routes, which
    # must not box each visit when the routes are not all the same type (a
    # different offspring law, kernel or `until`): memory should grow with the
    # number of routes, not with how many cases settled.
    stop_soon(rng, ind) = (ind.state[:stopped_time] = ind.infection_time + 5.0; nothing)
    same_type = BranchingProcess(
        Tuple(
            Infectiousness(
                FixedDayOffspring(d); kernel = Dirac(d + 0.5), until = (:stopped,)
            ) for d in 0:19
        )
    )
    mixed_types = BranchingProcess(
        (Infectiousness(Poisson(0.0); kernel = Uniform(0, 1)), same_type.infectiousness...)
    )
    run_once(model) = simulate(
        ModelSpec(model; attributes = stop_soon);
        n_initial = 2000, max_generations = 1, max_cases = nothing, rng = StableRNG(1)
    )
    run_once(same_type) # compile both before timing either
    run_once(mixed_types)
    same_type_bytes = @allocated run_once(same_type)
    mixed_types_bytes = @allocated run_once(mixed_types)
    # One extra route among twenty costs proportionally more, not the
    # order-of-magnitude more that boxing every visit to a heterogeneous
    # tuple did.
    @test mixed_types_bytes < 5 * same_type_bytes
end

# A wrapper of the kind written outside the package: it inherits the wrapped
# block's `standing_block` and, unless it says otherwise, its `may_lapse`.
struct SeasonalClosure{I <: EpiBranch.AbstractIntervention} <: EpiBranch.InterventionWrapper
    intervention::I
end
struct SeasonalClosureLapsing{I <: EpiBranch.AbstractIntervention} <: EpiBranch.InterventionWrapper
    intervention::I
end
EpiBranch.may_lapse(::SeasonalClosureLapsing) = true

@testset "A wrapper declares through may_lapse that its block can lift" begin
    rng = StableRNG(11)
    state = EpiBranch.new_state(
        BranchingProcess(Poisson(1.0), Exponential(1.0)),
        sir(100.0), NoAttributes(), rng
    )
    EpiBranch.add_individuals!(state, 2, [FlatBlock(1.0)])
    parent, contact = state.individuals[1], state.individuals[2]
    function permanent(iv)
        interventions = (iv,)
        return EpiBranch._permanently_blocked(
            state, parent, contact, 1.0, (), interventions
        )
    end
    @test !EpiBranch.may_lapse(FlatBlock(1.0))
    @test !EpiBranch.may_lapse(SeasonalClosure(FlatBlock(1.0)))
    @test EpiBranch.may_lapse(SeasonalClosureLapsing(FlatBlock(1.0)))
    @test permanent(FlatBlock(1.0))
    @test permanent(SeasonalClosure(FlatBlock(1.0)))
    @test !permanent(SeasonalClosureLapsing(FlatBlock(1.0)))
end

@testset "Recovery and Death close a window like the terminal Transition" begin

    hp = HomogeneousProcess(transmission_rate = 0.15, population_size = 1000)  # R0 = 0.75
    mean_size(prog) = sum(
        simulate(
            ModelSpec(hp; progression = prog); n_initial = 5, max_time = 400.0,
            rng = StableRNG(s)
        ).cumulative_cases for s in 1:20
    ) / 20
    ref = mean_size([Transition(:recovered; from = :infection, delay = Exponential(5.0), terminal = true)])
    rec = mean_size([Recovery(delay = Exponential(5.0), from = :infection)])
    dth = mean_size([Death(delay = Exponential(5.0), probability = 1.0, from = :infection)])
    @test ref < 100
    @test rec < 100
    @test dth < 100

    bp = BranchingProcess(Infectiousness(Poisson(3.0); kernel = Gamma(3.0, 2.0), until = (:died,)))
    frac(prog) = begin
        st = simulate(
            ModelSpec(bp; progression = prog); n_initial = 5000, max_generations = 1,
            max_cases = nothing, rng = StableRNG(1)
        )
        count(i -> is_infected(i) && i.generation == 1, st.individuals) / 5000
    end
    @test frac([Death(delay = 2.0, probability = 1.0, from = :infection)]) ≈ 3 * cdf(Gamma(3, 2), 2) atol = 0.03

    # A death that loses to recovery closes nothing.
    st = simulate(
        ModelSpec(
            bp; progression = [
                Recovery(delay = 1.0, from = :infection),
                Death(delay = 2.0, probability = 1.0, from = :infection),
            ]
        );
        n_initial = 50, max_generations = 0, rng = StableRNG(2)
    )
    @test all(i -> i.state[:recovered_time] == i.infection_time + 1.0, st.individuals)
    @test all(i -> i.state[:died] == false && i.state[:died_time] == Inf, st.individuals)
end

@testset "A seeded case is infected past a certain block, an introduced one is not" begin
    function seeded_race(seeded; declarations...)
        rng = StableRNG(1)
        state = EpiBranch.new_state(
            BranchingProcess(Poisson(0.0), Exponential(1.0)),
            AbstractClinicalTransition[], NoAttributes(), rng
        )
        interventions = [ProtectTo(1)]
        EpiBranch.add_individuals!(state, 1, interventions)
        EpiBranch._sellke_race!(
            state, [1], rng;
            from = :infection, until = (), interventions,
            introduction = (Exponential(1.0), Inf), targets = (i, st) -> (),
            seed! = (best, members, r) -> (best[1] = 1.0), seeded, declarations...
        )
        return only(individuals(state))
    end
    ind = seeded_race([1])
    @test is_infected(ind)
    @test ind.state[:seeded]
    @test !haskey(ind.state, :infection_route)
    @test !is_infected(seeded_race(nothing))
    @test !is_infected(seeded_race(Int[]))
    # a route that watches host records still takes the seeded opening
    watched = seeded_race([1]; watches = ((:tag,),))
    @test is_infected(watched) && watched.state[:seeded]
end

@testset "route_contacts applies traceable and contacts_from" begin
    ind = Individual(id = 1)
    ind.infection_time = 0.0
    nb(w, adj, i) = adj[i]
    household = RouteWindow(:household; removed_by_interventions = false, kernel = Exponential(1.0), reach = [[2, 3]])
    community = RouteWindow(
        :community; kernel = Exponential(1.0), reach = [[3, 4]], traceable = 0.3
    )
    routes = ((household, [[2, 3]]), (community, [[3, 4]]))
    contacts(rng) = EpiBranch.route_contacts(
        (w, adj, i) -> adj[i], routes, (), ind, 1, rng
    )
    # Household members are always named; a community-only contact is named
    # with probability `traceable`, and one met on both routes is always named.
    n = 4000
    rng = StableRNG(1)
    hits = [first.(contacts(rng)) for _ in 1:n]
    @test all(h -> 2 in h && 3 in h, hits)
    @test isapprox(count(h -> 4 in h, hits) / n, 0.3; atol = 0.03)

    # A route that is not traceable names nobody, and one whose event never
    # happened has no contacts.
    none = RouteWindow(:none; kernel = Exponential(1.0), traceable = 0)
    funeral = RouteWindow(
        :funeral; from = :died, until = (:buried,), kernel = Exponential(1.0),
        contacts_from = :died
    )
    rt = ((none, [[2]]), (funeral, [[3]]))
    @test isempty(EpiBranch.route_contacts((w, a, i) -> a[i], rt, (), ind, 1, StableRNG(1)))
    ind.state[:died_time] = 5.0
    @test EpiBranch.route_contacts((w, a, i) -> a[i], rt, (), ind, 1, StableRNG(1)) ==
        [(3, 5.0)]
end

@testset "route_contacts draws a distribution or function traceable for each pair" begin
    ind = Individual(id = 1)
    ind.infection_time = 0.0
    contacts(w, rng) = EpiBranch.route_contacts(
        (w, adj, i) -> adj[i], ((w, [[2, 3, 4]]),), (), ind, 1, rng
    )
    n = 4000
    for tr in (Beta(3, 7), (rng, ind) -> 0.3)
        w = RouteWindow(:community; kernel = Exponential(1.0), traceable = tr)
        rng = StableRNG(2)
        hits = [first.(contacts(w, rng)) for _ in 1:n]
        @test isapprox(count(h -> 2 in h, hits) / n, 0.3; atol = 0.03)
        # Each contact is drawn separately.
        @test any(h -> 2 in h && !(3 in h), hits)
    end
    @test length(contacts(RouteWindow(:a; kernel = nothing, traceable = Dirac(1.0)), StableRNG(1))) == 3
    @test isempty(contacts(RouteWindow(:a; kernel = nothing, traceable = Dirac(0.0)), StableRNG(1)))
    @test_throws ArgumentError contacts(
        RouteWindow(:a; kernel = nothing, traceable = Dirac(1.5)), StableRNG(1)
    )
end
