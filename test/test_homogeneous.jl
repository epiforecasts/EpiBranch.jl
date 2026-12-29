using Random

# A leaky vaccine written from outside the package: the whole population is
# dosed at `from_time`, and every exposure from then on is blocked with
# probability `leaky_efficacy`. The entire intervention is one competing risk, which
# is the shape the seam has to carry.
struct LeakyVaccine <: EpiBranch.AbstractIntervention
    leaky_efficacy::Float64
    from_time::Float64
end
function EpiBranch.competing_risk(v::LeakyVaccine, parent, contact, state)
    return Risk(event_time = v.from_time, block_probability = v.leaky_efficacy)
end

# The same leaky vaccine with its arguments typed, as the style guide asks for.
struct LeakyVaccineTyped <: EpiBranch.AbstractIntervention
    leaky_efficacy::Float64
    from_time::Float64
end
function EpiBranch.competing_risk(
        v::LeakyVaccineTyped, parent::Individual,
        contact::Individual, state::EpiBranch.SimulationState
    )
    return Risk(event_time = v.from_time, block_probability = v.leaky_efficacy)
end

struct ResolveInfectiousness <: EpiBranch.AbstractIntervention
    include_seeds::Bool
end
function EpiBranch.resolve_individual!(iv::ResolveInfectiousness, ind, state)
    if iv.include_seeds || ind.parent_id != 0
        ind.infectiousness = isodd(ind.id) ? 0.0 : 1.0
    end
    return nothing
end

struct RouteSelectedBlock <: EpiBranch.AbstractIntervention
    route::Symbol
end
function EpiBranch.risk_applies(iv::RouteSelectedBlock, route)
    return route !== nothing && route.name == iv.route
end
function EpiBranch.competing_risk(::RouteSelectedBlock, parent, contact, state)
    return Risk(block_probability = 1.0)
end
function EpiBranch.resolve_individual!(::RouteSelectedBlock, ind, state)
    return (ind.state[:route_block_resolved] = true)
end

# A terminal clinical transition written outside the package:
# declares `terminal_target` alongside `is_terminal`/`terminal_event`, so
# the `until`-coverage check can see it the same way it sees `Death`/`Recovery`.
struct LostToFollowUp <: EpiBranch.AbstractClinicalTransition end
EpiBranch.is_terminal(::LostToFollowUp) = true
EpiBranch.terminal_target(::LostToFollowUp) = :lost
function EpiBranch.resolve_individual!(::LostToFollowUp, ind, state)
    ind.state[:lost_time] = 3.0
    return nothing
end
function EpiBranch.terminal_event(::LostToFollowUp, individual)
    t = get(individual.state, :lost_time, Inf)
    return isfinite(t) ? (t, :lost) : nothing
end

struct PeopleOnlyState <: EpiBranch.AbstractSimulationState
    people::Dict{Int, Individual{Float64}}
end
EpiBranch.individuals(s::PeopleOnlyState) = s.people

@testset "HomogeneousProcess (Sellke fixed pool)" begin
    @testset "Pool risk selection preserves other intervention hooks" begin
        process = HomogeneousProcess(; transmission_rate = 20.0, population_size = 20)
        progression = [
            Transition(
                :recovered; from = :infection,
                delay = 10.0, terminal = true
            ),
        ]
        run(ivs) = simulate(
            ModelSpec(process; progression, interventions = ivs);
            rng = StableRNG(1)
        )
        baseline = run(AbstractIntervention[])
        for iv in (
                RouteSelectedBlock(:household),
                Scheduled(
                    Scheduled(
                        RouteSelectedBlock(:household);
                        start_time = 0.0
                    ); start_time = 0.0
                ),
            )
            selected = run([iv])
            @test selected.cumulative_cases == baseline.cumulative_cases == 20
            @test getfield.(individuals(selected), :infection_time) ==
                getfield.(individuals(baseline), :infection_time)
            @test all(
                get(ind.state, :route_block_resolved, false)
                    for ind in individuals(selected)
            )
        end
        @test run([RouteSelectedBlock(:transmission)]).cumulative_cases == 1
    end

    @testset "Infector selection uses traits set during resolution" begin
        for include_seeds in (true, false)
            model = ModelSpec(
                HomogeneousProcess(; transmission_rate = 4.0, population_size = 100);
                progression = [
                    Transition(
                        :recovered; from = :infection,
                        delay = 10.0, terminal = true
                    ),
                ],
                interventions = [ResolveInfectiousness(include_seeds)]
            )
            state = simulate(model; n_initial = 20, rng = MersenneTwister(1))
            parents = [ind.parent_id for ind in individuals(state) if ind.parent_id != 0]
            @test !isempty(parents)
            @test any(ind.infectiousness == 0 for ind in individuals(state))
            @test all(individuals(state)[id].infectiousness > 0 for id in parents)
        end
    end

    @testset "A scheduled block expires after blocked contacts" begin
        model = ModelSpec(
            HomogeneousProcess(; transmission_rate = 20.0, population_size = 20);
            progression = [
                Transition(
                    :recovered; from = :infection,
                    delay = 10.0, terminal = true
                ),
            ],
            interventions = [Scheduled(LeakyVaccine(1.0, 0.0); end_time = 1.0)]
        )
        state = simulate(model; n_initial = 2, rng = StableRNG(1))
        secondary = filter(ind -> ind.parent_id != 0, individuals(state))
        @test !isempty(secondary)
        @test all(ind.infection_time > 1.0 for ind in secondary)
    end

    @testset "deterministic final size (major outbreaks)" begin
        # With β = 2 and mean infectious period 1, R0 = β·E[T] = 2; the
        # deterministic attack rate solves z = 1 - exp(-R0·z), z ≈ 0.7968.
        # Conditioning on major outbreaks, the mean should match.
        N = 3000
        m = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = N);
            progression = [
                Transition(
                    :recovered; from = :infection,
                    delay = Exponential(1.0), terminal = true
                ),
            ]
        )
        finals = [
            simulate(m; rng = StableRNG(s), n_initial = 5).cumulative_cases
                for s in 1:40
        ]
        z = 0.7968
        major = filter(x -> x > 0.3 * N, finals)
        @test length(major) > 20                 # most seeds take off at R0 = 2
        @test all(x -> x <= N, finals)            # final size never exceeds the pool
        @test isapprox(mean(major) / N, z; atol = 0.03)
    end

    @testset "sub-critical outbreaks stay small" begin
        # β = 0.5 with mean infectious period 1 gives R0 = 0.5 < 1.
        N = 2000
        m = ModelSpec(
            HomogeneousProcess(; transmission_rate = 0.5, population_size = N);
            progression = [
                Transition(
                    :recovered; from = :infection, delay = 1.0,
                    terminal = true
                ),
            ]
        )
        finals = [
            simulate(m; rng = StableRNG(s), n_initial = 1).cumulative_cases
                for s in 1:100
        ]
        @test mean(finals) < 0.1 * N
    end

    @testset "saturation infects the whole pool" begin
        N = 200
        m = ModelSpec(
            HomogeneousProcess(; transmission_rate = 100.0, population_size = N);
            progression = [
                Transition(
                    :recovered; from = :infection, delay = 1.0,
                    terminal = true
                ),
            ]
        )
        finals = [
            simulate(m; rng = StableRNG(s), n_initial = 1).cumulative_cases
                for s in 1:20
        ]
        @test mean(finals) > 0.98 * N
        @test all(x -> x <= N, finals)
    end

    @testset "depletion is real (final size ≤ N)" begin
        N = 300
        m = ModelSpec(
            HomogeneousProcess(; transmission_rate = 5.0, population_size = N);
            progression = [
                Transition(
                    :recovered; from = :infection, delay = 1.0,
                    terminal = true
                ),
            ]
        )
        for s in 1:20
            @test simulate(m; rng = StableRNG(s), n_initial = 2).cumulative_cases <= N
        end
    end

    @testset "isolation shortens the outbreak" begin
        N = 1000
        base = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = N);
            progression = [
                Transition(
                    :recovered; from = :infection,
                    delay = Exponential(1.0), terminal = true
                ),
            ]
        )
        # An early isolation transition closes the infectious window (`:isolated`
        # is in the default `until`), curtailing spread.
        iso = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = N);
            progression = [
                Transition(
                    :recovered; from = :infection,
                    delay = Exponential(1.0), terminal = true
                ),
                Transition(:isolated; from = :infection, delay = (rng, ind) -> 0.1),
            ]
        )
        base_mean = mean(
            simulate(base; rng = StableRNG(s), n_initial = 3).cumulative_cases
                for s in 1:30
        )
        iso_mean = mean(
            simulate(iso; rng = StableRNG(s), n_initial = 3).cumulative_cases
                for s in 1:30
        )
        @test iso_mean < base_mean
    end

    @testset "Isolation intervention shortens the outbreak" begin
        # The Isolation *intervention* (not a Transition) must act on the pool:
        # its resolve_individual! runs in the Sellke loop and its isolation time
        # closes the infectious window. Onset comes from a progression transition
        # so it is anchored on the real infection time.
        N = 1000
        prog = [
            Transition(:onset; from = :infection, delay = 0.1),
            Transition(
                :recovered; from = :infection,
                delay = Exponential(1.0), terminal = true
            ),
        ]
        base = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = N);
            progression = prog
        )
        iso = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = N);
            progression = prog,
            interventions = [Isolation(delay = Exponential(0.1), duration = Inf)]
        )

        base_mean = mean(
            simulate(base; rng = StableRNG(s), n_initial = 3).cumulative_cases
                for s in 1:20
        )
        iso_mean = mean(
            simulate(iso; rng = StableRNG(s), n_initial = 3).cumulative_cases
                for s in 1:20
        )
        # Fast isolation pushes R below 1: the outbreak is curtailed.
        @test iso_mean < 0.1 * base_mean

        # A case's isolation time is actually written (the hook ran).
        state = simulate(iso; rng = StableRNG(1), n_initial = 3)
        @test any(isfinite(EpiBranch.isolation_time(ind)) for ind in individuals(state))
    end

    @testset "Interventions the pool offers to every member or group" begin
        prog = [
            Transition(
                :recovered; from = :infection,
                delay = Exponential(1.0), terminal = true
            ),
        ]
        # `MassVaccination` declares `acts_on_population`, so the pool offers
        # it to every member before the race starts, whether or not it names
        # contacts, and doses the population.
        mass = ModelSpec(
            HomogeneousProcess(; transmission_rate = 1.5, population_size = 200);
            progression = prog,
            interventions = [MassVaccination(leaky_efficacy = 0.8, eligibility_time = 0.0)]
        )
        dosed = @test_logs min_level = Base.CoreLogging.Warn simulate(
            mass; rng = StableRNG(1), n_initial = 2
        )
        @test any(is_vaccinated, individuals(dosed))

        # `GroupVaccination` declares `needs_contacts = false`, so it finds a
        # case's group through its `group_key` on the pool, which names no
        # contacts, exactly as it would through a traced contact elsewhere.
        onsets_for_group = clinical_presentation(
            incubation_period = Dirac(0.0), prob_asymptomatic = 0.0
        )
        gv = GroupVaccination(
            leaky_efficacy = 0.8, eligibility = OnSymptomOnset(),
            group_key = :group, dose_delay = 0.0
        )
        grouped = ModelSpec(
            HomogeneousProcess(; transmission_rate = 1.5, population_size = 200);
            progression = prog,
            attributes = [onsets_for_group, (rng, ind) -> (ind.state[:group] = 1)],
            interventions = [gv]
        )
        dosed = @test_logs min_level = Base.CoreLogging.Warn simulate(
            grouped; rng = StableRNG(1), n_initial = 2
        )
        @test any(is_vaccinated, individuals(dosed))

        # Nesting `Scheduled` inside `CapacityConstrained` must not be mistaken
        # for an action producer: `Scheduled`'s own `intervention_actions`
        # method is only the blanket forwarding every `InterventionWrapper`
        # inherits, so discovery must unwrap past it to `Isolation`, which has
        # no such method at all.
        cc_scheduled = CapacityConstrained(
            Scheduled(
                Isolation(delay = 1.0, duration = 5.0);
                start_time = 1.0
            );
            budget_per_period = 1.0
        )
        @test !EpiBranch.discovers_actions(cc_scheduled)
        # The package's own isolation, scheduled or not, warns about nothing.
        prog_pool = HomogeneousProcess(; transmission_rate = 1.5, population_size = 200)
        onsets = clinical_presentation(
            incubation_period = LogNormal(-1.0, 0.3),
            prob_asymptomatic = 0.0
        )
        honoured = [
            Isolation(delay = Exponential(0.5), duration = Inf),
            Scheduled(
                Isolation(
                    delay = Exponential(0.5),
                    post_isolation_transmission = 0.5, duration = Inf
                );
                start_time = 1.0
            ),
            # Rations through `resolve_individual!` and `reset!`, needing no
            # candidates or contacts: must not be mistaken for an action
            # producer either, the same as `cc_scheduled` above.
            CapacityConstrained(
                Isolation(delay = Exponential(0.5), duration = Inf);
                budget_per_period = 1.0
            ),
        ]
        @test_logs min_level = Base.CoreLogging.Warn simulate(
            ModelSpec(
                prog_pool; progression = prog, interventions = honoured,
                attributes = onsets
            );
            rng = StableRNG(1), n_initial = 2
        )

        # The residual transmission leaky isolation leaves is a per-contact
        # block, which the pool resolves on each contact it delivers.
        # It warns about nothing, and it bites in proportion to the residual.
        pool = HomogeneousProcess(; transmission_rate = 2.0, population_size = 500)
        onsets = clinical_presentation(
            incubation_period = LogNormal(-1.0, 0.3),
            prob_asymptomatic = 0.0
        )
        leaky(residual) = [
            Isolation(
                delay = Exponential(0.5),
                post_isolation_transmission = residual, duration = Inf
            ),
        ]
        mean_size(ivs) = sum(
            simulate(
                ModelSpec(
                    pool; progression = prog, interventions = ivs,
                    attributes = onsets
                );
                rng = StableRNG(s), n_initial = 5
            ).cumulative_cases
                for s in 1:100
        ) / 100
        base_mean = mean_size(AbstractIntervention[])
        # Residual 1.0 is no isolation at all; 0.9 barely reduces transmission;
        # 0.2 cuts most of it. (Isolation draws its own delays either way, so
        # residual 1.0 gives the same process off a different rng stream.)
        @test isapprox(mean_size(leaky(1.0)), base_mean; rtol = 0.1)
        @test isapprox(mean_size(leaky(0.9)), base_mean; rtol = 0.1)
        @test mean_size(leaky(0.2)) < 0.5 * base_mean
    end

    @testset "per-individual susceptibility and infectiousness apply on the pool" begin
        # Both multipliers thin the hazard on the pool: susceptibility scales
        # the pressure a susceptible absorbs and infectiousness the weight an
        # infective adds to the force, so susceptibility m matches beta scaled
        # by m rather than a per-contact block.
        N = 500
        prog = [
            Transition(
                :recovered; from = :infection,
                delay = Exponential(1.0), terminal = true
            ),
        ]
        pool = HomogeneousProcess(; transmission_rate = 2.0, population_size = N)
        mean_size(attrs) = sum(
            simulate(
                ModelSpec(pool; progression = prog, attributes = attrs);
                rng = StableRNG(s), n_initial = 3
            ).cumulative_cases
                for s in 1:15
        ) / 15

        full = mean_size(transmission_traits(susceptibility = 1.0))
        @test mean_size(transmission_traits(susceptibility = 0.5)) < full
        @test mean_size(transmission_traits(susceptibility = 0.2)) <
            mean_size(transmission_traits(susceptibility = 0.5))
        # Susceptibility 0 blocks every contact, so only the seeds are infected.
        none = simulate(
            ModelSpec(
                pool; progression = prog,
                attributes = transmission_traits(susceptibility = 0.0)
            );
            rng = StableRNG(1), n_initial = 3
        )
        @test none.cumulative_cases == 3

        # Infectiousness acts on the other side of the same pair.
        @test mean_size(transmission_traits(infectiousness = 0.5)) < full
        silent = simulate(
            ModelSpec(
                pool; progression = prog,
                attributes = transmission_traits(infectiousness = 0.0)
            );
            rng = StableRNG(1), n_initial = 3
        )
        @test silent.cumulative_cases == 3

        # Infectiousness is each infective's weight in the force, so a case
        # contributing none is never named as a parent, and the weighted count
        # returns to exactly zero when the last of them recovers: fractional
        # weights added and subtracted in different orders would otherwise leave
        # a residual force and infect the rest at absurd times.
        half_silent = ModelSpec(
            pool; progression = prog,
            attributes = transmission_traits(
                infectiousness = (rng, ind) -> rand(rng) < 0.5 ? 0.0 : 1.0
            )
        )
        for s in 1:5
            st = simulate(half_silent; rng = StableRNG(s), n_initial = 20)
            parents = [
                ind.parent_id
                    for ind in individuals(st)
                    if is_infected(ind) && ind.parent_id > 0
            ]
            @test !isempty(parents)
            @test all(p -> individuals(st)[p].infectiousness > 0, parents)
        end
        varied = ModelSpec(
            pool; progression = prog,
            attributes = transmission_traits(infectiousness = Uniform(0, 1))
        )
        @test maximum(
            maximum(
                ind.infection_time
                    for ind in simulate(varied; rng = StableRNG(s), n_initial = 5).individuals
                    if is_infected(ind)
            ) for s in 1:20
        ) < 1.0e3

        # The traits scale every pair's rate, so a susceptibility of s is the
        # same process as a transmission rate scaled by s. Compare attack rates
        # away from R0 = 1, where 40 runs cannot pin the mean down.
        double_beta = HomogeneousProcess(; transmission_rate = 4.0, population_size = N)
        scaled = sum(
            simulate(
                ModelSpec(pool; progression = prog);
                rng = StableRNG(s), n_initial = 3
            ).cumulative_cases
                for s in 1:40
        ) / 40
        blocked = sum(
            simulate(
                ModelSpec(
                    double_beta; progression = prog,
                    attributes = transmission_traits(susceptibility = 0.5)
                );
                rng = StableRNG(s), n_initial = 3
            ).cumulative_cases
                for s in 1:40
        ) / 40
        @test isapprox(blocked, scaled; rtol = 0.15)
    end

    @testset "a user-defined leaky vaccination bites on the pool" begin
        # The seam is open from outside: an intervention returning a time-tagged
        # Risk changes the pool's results without touching the package.
        N = 600
        prog = [
            Transition(
                :recovered; from = :infection,
                delay = Exponential(1.0), terminal = true
            ),
        ]
        pool = HomogeneousProcess(; transmission_rate = 2.0, population_size = N)
        mean_size(ivs) = sum(
            simulate(
                ModelSpec(pool; progression = prog, interventions = ivs);
                rng = StableRNG(s), n_initial = 3
            ).cumulative_cases
                for s in 1:15
        ) / 15

        base = mean_size(AbstractIntervention[])
        # The same risk with typed arguments is found and applied the same way.
        @test mean_size([LeakyVaccineTyped(0.5, 0.0)]) ==
            mean_size([LeakyVaccine(0.5, 0.0)])
        @test mean_size([LeakyVaccine(0.0, 0.0)]) == base
        @test mean_size([LeakyVaccine(0.5, 0.0)]) < 0.9 * base
        @test mean_size([LeakyVaccine(1.0, 0.0)]) == 3         # only the seeds
        # A dose that arrives after the outbreak has burnt out changes nothing.
        @test mean_size([LeakyVaccine(1.0, 1000.0)]) == base
        # A risk that reads the exposure from the contact's `infection_time` sees
        # the time of the contact being resolved, so protection from just after
        # the seeds blocks every contact.
        @test mean_size([ProtectFromExposure(1.0e-9)]) == 3
    end

    @testset "a pool that can never finish is refused, not looped" begin
        # With no removal transition the infectious window never closes, so the
        # force of infection never decays; with every contact certainly blocked
        # by a risk there is no end to reach. The pool says so rather than
        # spinning. (A susceptibility of zero is no such case: it is an infinite
        # threshold, so no contact is ever delivered and the run ends at once.)
        pool40 = HomogeneousProcess(; transmission_rate = 2.0, population_size = 40)
        m = ModelSpec(pool40; interventions = [LeakyVaccine(1.0, 0.0)])
        @test_throws ArgumentError simulate(m; rng = StableRNG(1), n_initial = 2)
        @test simulate(
            ModelSpec(pool40; attributes = transmission_traits(susceptibility = 0.0));
            rng = StableRNG(1), n_initial = 2
        ).cumulative_cases == 2

        # Even a risk that sometimes permits infection has no finite contact
        # budget here. Use susceptibility for this static proportional effect.
        rare = ModelSpec(pool40; interventions = [LeakyVaccine(1.0 - 1.0e-4, 0.0)])
        @test_throws ArgumentError simulate(rare; rng = StableRNG(1), n_initial = 2)
        scaled = ModelSpec(
            pool40;
            attributes = transmission_traits(susceptibility = 1.0e-4)
        )
        @test simulate(scaled; rng = StableRNG(1), n_initial = 2).cumulative_cases == 40

        # A removal transition is all it takes: the outbreak ends at the seeds.
        with_removal = ModelSpec(
            pool40;
            progression = [
                Transition(
                    :recovered; from = :infection,
                    delay = Exponential(1.0), terminal = true
                ),
            ],
            interventions = [LeakyVaccine(1.0, 0.0)]
        )
        @test simulate(with_removal; rng = StableRNG(1), n_initial = 2).cumulative_cases ==
            2
    end

    @testset "a non-exclusive terminal gate refuses with a pointed hint" begin
        # Two terminal transitions gated independently at p and 1 - p leave
        # about p(1 - p) of cases with neither outcome, so their infectious
        # window never closes, and ten seeds make one such case all but
        # certain; with a blocking risk in play, the rejection sampler cannot
        # find a way out either — and should say why rather than just naming
        # the symptom.
        pool40 = HomogeneousProcess(; transmission_rate = 2.0, population_size = 40)
        non_exclusive = [
            Transition(
                :recovered; from = :infection, delay = Exponential(1.0),
                probability = 0.36, terminal = true
            ),
            Transition(
                :died; from = :infection, delay = Exponential(1.0),
                probability = 0.64, terminal = true
            ),
        ]
        m = @test_logs (:warn, r"gated below.*probability 1") match_mode = :any ModelSpec(
            pool40; progression = non_exclusive, interventions = [LeakyVaccine(1.0, 0.0)]
        )
        err = try
            simulate(m; rng = StableRNG(3), n_initial = 10)
            nothing
        catch caught
            caught
        end
        @test err isa ArgumentError
        @test occursin("infectious window never closes", err.msg)
        @test occursin("exclusive_probabilities", err.msg)
    end

    @testset "Scheduled interventions gate on the isolation's own time on the pool" begin
        # The loop exposes each case's infection time as the running clock,
        # but `Scheduled(Isolation; start_time)` checks the isolation's own
        # time against it, so start_time curtails when the policy takes
        # effect without needing a case's own infection to fall inside it.
        N = 1000
        prog = [
            Transition(:onset; from = :infection, delay = 0.1),
            Transition(
                :recovered; from = :infection,
                delay = Exponential(1.0), terminal = true
            ),
        ]
        mk(start_time) = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = N);
            progression = prog,
            interventions = [
                Scheduled(
                    Isolation(delay = Exponential(0.1), duration = Inf); start_time
                ),
            ]
        )
        mean_cc(m) = mean(
            simulate(m; rng = StableRNG(s), n_initial = 3).cumulative_cases
                for s in 1:15
        )

        base = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = N);
            progression = prog
        )
        # Active from t = 0: curtails hard. Start far past the outbreak: barely.
        @test mean_cc(mk(0.0)) < 0.1 * mean_cc(base)
        @test mean_cc(mk(1000.0)) > 0.5 * mean_cc(base)

        # Mid start_time gates on the isolation's own time, not the case's
        # infection time: a case infected just before it can still be
        # isolated once its own isolation falls after it.
        st = simulate(mk(3.0); rng = StableRNG(1), n_initial = 10)
        @test all(
            ind -> !is_isolated(ind) || isolation_time(ind) >= 3.0, individuals(st)
        )
        @test any(ind -> ind.infection_time < 3.0 && is_isolated(ind), individuals(st))
        @test any(ind -> ind.infection_time >= 3.0 && is_isolated(ind), individuals(st))
    end

    @testset "removal before infectious onset never infects" begin
        # A latent period opens the window at :infectious, but isolation comes
        # first (close_t <= open_t). Such a case is never infectious: it must be
        # skipped rather than pop a close event against an id never made infectious.
        N = 100
        progression = [
            Transition(:infectious; from = :infection, delay = (rng, ind) -> 5.0),
            Transition(
                :recovered; from = :infectious,
                delay = (rng, ind) -> 1.0, terminal = true
            ),
            Transition(:isolated; from = :infection, delay = (rng, ind) -> 0.1),
        ]
        # The infectious window is derived to open at :infectious (a latent period
        # produces it).
        @test EpiBranch.infectious_from(progression) === :infectious
        m = ModelSpec(
            HomogeneousProcess(; transmission_rate = 5.0, population_size = N);
            progression = progression
        )
        # No index case reaches :infectious, so no secondary transmission occurs
        # and the run completes with only the seeds infected.
        state = simulate(m; rng = StableRNG(1), n_initial = 5)
        @test state.cumulative_cases == 5
    end

    @testset "onset is measured from each case's own infection time" begin
        # Pool members are created, and their incubation periods drawn, before
        # the pool sets their infection times. Isolation depends on onset, so
        # onset must be counted from the time each case was infected.
        clinical = clinical_presentation(incubation_period = LogNormal(1.0, 0.3))
        iso = Isolation(
            delay = Exponential(1.0),
            test_sensitivity = 1.0, duration = Inf
        )
        m = ModelSpec(
            HomogeneousProcess(; transmission_rate = 1.0, population_size = 500);
            progression = [
                Transition(
                    :recovered; from = :infection, delay = 10.0,
                    terminal = true
                ),
            ],
            attributes = clinical, interventions = [iso]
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
    end

    @testset "line list and timing" begin
        progression = [
            Transition(:infectious; from = :infection, delay = Exponential(1.0)),
            Transition(
                :recovered; from = :infectious, delay = Exponential(2.0),
                terminal = true
            ),
        ]
        @test EpiBranch.infectious_from(progression) === :infectious
        m = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = 500);
            progression = progression
        )
        state = simulate(m; rng = StableRNG(1), n_initial = 5)
        ll = linelist(state)
        @test size(ll, 1) == state.cumulative_cases
        @test EpiBranch._timetype(state) === Float64
        @test :date_infectious in propertynames(ll)
        @test :date_recovered in propertynames(ll)
    end

    @testset "contacts() lists every infector-infectee pair the race settled" begin
        m = ModelSpec(HomogeneousProcess(; transmission_rate = 2.0, population_size = 200))
        state = simulate(m; rng = StableRNG(1), n_initial = 5)
        df = contacts(state)
        @test size(df, 1) == count(!=(0), linelist(state).parent_id)
        @test all(df.infected)
        expected = Set((ind.parent_id, ind.id) for ind in individuals(state) if ind.parent_id != 0)
        @test Set(zip(df.from, df.to)) == expected
    end

    @testset "transmission_rate is the transmission parameter" begin
        # β is the per-infective rate, stored and used directly (no R0 map).
        p = HomogeneousProcess(; transmission_rate = 2.0, population_size = 100)
        @test p.transmission_rate == 2.0
        # `transmission_rate` is required.
        @test_throws UndefKeywordError HomogeneousProcess(; population_size = 10)
        # β must be finite and non-negative; negative, infinite and NaN rates
        # are rejected before they reach the Sellke hazard.
        @test_throws ArgumentError HomogeneousProcess(;
            transmission_rate = -1.0,
            population_size = 10
        )
        @test_throws ArgumentError HomogeneousProcess(;
            transmission_rate = Inf,
            population_size = 10
        )
        @test_throws ArgumentError HomogeneousProcess(;
            transmission_rate = NaN,
            population_size = 10
        )
        # β = 0 (no transmission) is a valid degenerate model.
        @test HomogeneousProcess(;
            transmission_rate = 0.0,
            population_size = 10
        ).transmission_rate == 0.0
        # A non-positive population is rejected at construction.
        @test_throws ArgumentError HomogeneousProcess(;
            transmission_rate = 2.0,
            population_size = 0
        )
    end

    @testset "a calendar schedule scales β" begin
        p = HomogeneousProcess(;
            transmission_rate = 0.4, calendar = Steps([30.0], [1.0, 0.5]),
            population_size = 1000
        )
        @test p.calendar isa Steps
        @test_throws "calendar" HomogeneousProcess(;
            transmission_rate = Steps([30.0], [0.4, 0.2]), population_size = 1000
        )

        N = 3000
        β = 2.0
        prog = [
            Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true),
        ]
        attack_rate(process, s) = count(
            is_infected,
            simulate(
                ModelSpec(process; progression = prog); n_initial = 5, rng = StableRNG(s)
            ).individuals
        ) / N

        # A schedule with its one break far beyond any outbreak's reach is a
        # constant rate in disguise, so it reproduces the same final-size law
        # as a plain β (z ≈ 0.7968 at R0 = 2, mean infectious period 1).
        steady = HomogeneousProcess(;
            transmission_rate = 1.0, calendar = Steps([1.0e6], [β, β]), population_size = N
        )
        finals = [attack_rate(steady, s) for s in 1:40]
        major = filter(>(0.3), finals)
        @test length(major) > 20
        @test isapprox(mean(major), 0.7968; atol = 0.03)

        # A lockdown that turns transmission off shortly after the outbreak
        # starts leaves far fewer cases than one that never does.
        lockdown = HomogeneousProcess(;
            transmission_rate = 1.0, calendar = Steps([0.2], [β, 0.0]), population_size = N
        )
        unrestricted = HomogeneousProcess(; transmission_rate = β, population_size = N)
        cut = mean(attack_rate(lockdown, s) for s in 1:40)
        full = mean(attack_rate(unrestricted, s) for s in 1:40)
        @test cut < full / 2
    end

    @testset "a bounded calendar thins at its own bound" begin
        # `Seasonal` declares a bound (`1 + amplitude`), so mass action thins at
        # it rather than sampling every pair directly; a plain function with the
        # same multiplier has no declared bound and takes the O(N) route
        # instead. The two must still settle the same process.
        N = 50
        prog = [
            Transition(:recovered; from = :infection, delay = Exponential(1.0), terminal = true),
        ]
        seasonal = Seasonal(; amplitude = 0.6, peak_day = 0.0, period = 20.0)
        plain = t -> EpiBranch.calendar_multiplier(seasonal, t)
        @test EpiBranch.calendar_bound(seasonal) !== nothing
        @test EpiBranch.calendar_bound(plain) === nothing
        attack_rate(rate, s) = count(
            is_infected,
            simulate(
                ModelSpec(
                    HomogeneousProcess(; transmission_rate = 1.0, calendar = rate, population_size = N);
                    progression = prog
                );
                n_initial = 5, rng = StableRNG(s)
            ).individuals
        ) / N
        reps = 100
        bounded = [attack_rate(seasonal, s) for s in 1:reps]
        direct = [attack_rate(plain, s) for s in 10_000 .+ (1:reps)]
        se = sqrt(var(bounded) / reps + var(direct) / reps)
        @test abs(mean(bounded) - mean(direct)) < 4 * se
    end

    @testset "a blocked mass-action contact redraws against the same calendar" begin
        # `route_pair_kernel` is asked only once a proposed contact is blocked
        # by a competing risk, to redraw the pair's next one; with a calendar
        # in force it must scale that redraw too, phased from the infector's
        # own window opening.
        N = 10
        schedule = Steps([1.5], [1.0, 0.25])
        process = HomogeneousProcess(;
            transmission_rate = 1.0, calendar = schedule, population_size = N
        )
        state = EpiBranch.new_state(process, Transition[], NoAttributes(), StableRNG(1))
        EpiBranch.add_individuals!(
            state, N, AbstractIntervention[]; setup = (ind, i) -> nothing
        )
        m = EpiBranch.MassAction(
            state, collect(1:N);
            rate = (_, _) -> 1 / N, calendar = schedule, from = :infection
        )
        infector = individuals(state)[1]
        infector.infection_time = 2.0
        kernel = EpiBranch.route_pair_kernel(m, 1, 2, state)
        integrated(t) = min(t, 1.5) + 0.25 * max(t - 1.5, 0.0)
        for d in (2.3, 4.0)
            τ = d - infector.infection_time
            @test EpiBranch.cumhazard(kernel, τ) ≈
                (integrated(d) - integrated(infector.infection_time)) / N
        end
    end

    # A small helper that runs structured mass action on the race directly: tag
    # a real attribute (`:age_band`) on a fixed population of size N via
    # `band_of`, name it as the mixing attribute with `mixing_by = (:age_band,)`,
    # supply the pair rate between bands, and return the state.
    function _run_mixing(
            N, band_of, rate; n_initial = 5, rng,
            interventions = AbstractIntervention[], setup! = ind -> nothing
        )
        process = HomogeneousProcess(; transmission_rate = 1.0, population_size = N)
        prog = [
            Transition(:onset; from = :infection, delay = 0.1),
            Transition(
                :recovered; from = :infection, delay = Exponential(1.0),
                terminal = true
            ),
        ]
        state = EpiBranch.new_state(process, prog, NoAttributes(), rng)
        EpiBranch.add_individuals!(
            state, N, interventions;
            setup = (ind, i) -> begin
                ind.state[:age_band] = band_of(ind)
                setup!(ind)
            end
        )
        members = collect(1:N)
        EpiBranch._sellke_race!(
            state, members, rng;
            seed! = (best, _, r) -> (best[randperm(r, N)[1:n_initial]] .= 0),
            targets = EpiBranch.MassAction(
                state, members; mixing_by = (:age_band,), rate, from = :infection
            ),
            from = :infection, until = (:recovered,),
            interventions
        )
        return state
    end
    band(ind) = ind.state[:age_band]
    infected(state) = filter(is_infected, individuals(state))

    @testset "two-band uniform matrix reduces to one population" begin
        # Two bands with uniform contact behave as a single population of size N:
        # every pair meets at β/N regardless of band, so the major-outbreak
        # attack rate matches the homogeneous law (z ≈ 0.7968 at R0 = 2, since
        # β = 2 and mean infectious period = 1).
        N = 3000
        β = 2.0
        band_of = ind -> (ind.id <= N ÷ 2 ? 1 : 2)
        finals = [
            length(infected(_run_mixing(N, band_of, (_, _) -> β / N; rng = StableRNG(s))))
                for s in 1:40
        ]
        major = filter(x -> x > 0.3 * N, finals)
        @test length(major) > 20
        @test all(x -> x <= N, finals)
        @test isapprox(mean(major) / N, 0.7968; atol = 0.03)
    end

    @testset "asymmetric mixing orders attack rates" begin
        # A 2×2 contact matrix keyed by band, where band 1 mixes far more than
        # band 2: M[b, h] is the rate at which one band-h infective contacts the
        # half of the population in band b, so each pair meets at M[b, h]/half.
        # The high-contact band should suffer a strictly higher attack rate than
        # the low-contact band, over replicates.
        N = 2000
        half = N ÷ 2
        M = [3.0 0.5; 0.5 0.5]
        band_of = ind -> (ind.id <= half ? 1 : 2)
        rate = (from, to) -> M[to[1], from[1]] / half
        ar1 = Float64[]
        ar2 = Float64[]
        for s in 1:40
            bands = band.(infected(_run_mixing(N, band_of, rate; n_initial = 10, rng = StableRNG(s))))
            n1 = count(==(1), bands)
            n2 = count(==(2), bands)
            # Keep major outbreaks only, so the ordering is about who is hit hardest.
            (n1 + n2) > 0.3 * N || continue
            push!(ar1, n1 / half)
            push!(ar2, n2 / half)
        end
        @test length(ar1) > 20
        @test mean(ar1) > mean(ar2)
    end

    @testset "structured mixing attributes each contact to its infector" begin
        # Two bands that never mix. Every contact comes from a member of the
        # infector's own band, so every case's parent shares its band, band 1's
        # attack rate is the SIR final size at R0 = 2 whatever band 2's traits
        # are, and a risk that reads the infector, such as a leaky isolation,
        # acts within each band.
        N = 2000
        half = N ÷ 2
        band_of = ind -> (ind.id <= half ? 1 : 2)
        rate = (from, to) -> from == to ? 2.0 / half : 0.0
        band1_attack(state) = count(ind -> band(ind) == 1, infected(state)) / half
        major(ars) = mean(filter(>(0.2), ars))
        run_bands(s; kwargs...) = _run_mixing(
            N, band_of, rate; n_initial = 20, rng = StableRNG(s), kwargs...
        )

        state = run_bands(1)
        @test all(infected(state)) do ind
            ind.parent_id == 0 || band(individuals(state)[ind.parent_id]) == band(ind)
        end

        base = major([band1_attack(run_bands(s)) for s in 1:30])
        immune2 = major(
            [band1_attack(run_bands(s; setup! = ind -> band(ind) == 2 && (ind.susceptibility = 0.0))) for s in 1:30]
        )
        silent2 = major(
            [band1_attack(run_bands(s; setup! = ind -> band(ind) == 2 && (ind.infectiousness = 0.0))) for s in 1:30]
        )
        @test isapprox(base, 0.7968; atol = 0.03)
        @test isapprox(immune2, 0.7968; atol = 0.03)
        @test isapprox(silent2, 0.7968; atol = 0.03)

        leaky = Isolation(
            delay = 0.1, post_isolation_transmission = 0.5,
            duration = Inf
        )
        @test major([band1_attack(run_bands(s; interventions = [leaky])) for s in 1:30]) < base
    end

    @testset "susceptibility thins mass action exactly" begin
        # Proposals are sampled at the largest susceptibility and thinned to each
        # member's own, so half the population at 0.4 must give the same process
        # as two bands whose pair rates are scaled by the contacted band's 0.4.
        N = 400
        β = 2.5
        prog = [
            Transition(
                :recovered; from = :infection, delay = Exponential(1.0),
                terminal = true
            ),
        ]
        lower_half = transmission_traits(
            susceptibility = (rng, ind) -> ind.id <= N ÷ 2 ? 1.0 : 0.4
        )
        thinned = [
            simulate(
                ModelSpec(
                    HomogeneousProcess(; transmission_rate = β, population_size = N);
                    progression = prog, attributes = lower_half
                );
                n_initial = 5, rng = StableRNG(s)
            ).cumulative_cases
                for s in 1:1500
        ]
        band_of = ind -> (ind.id <= N ÷ 2 ? 1 : 2)
        rate = (from, to) -> β / N * (to[1] == 1 ? 1.0 : 0.4)
        banded = [
            length(infected(_run_mixing(N, band_of, rate; rng = StableRNG(10_000 + s))))
                for s in 1:1500
        ]
        se = sqrt(var(thinned) / 1500 + var(banded) / 1500)
        @test abs(mean(thinned) - mean(banded)) < 4 * se
    end

    @testset "conditioned simulation and show" begin
        prog = sir(1.0)
        spec = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = 500);
            progression = prog
        )
        # `condition` retries until the final size falls in the range
        state = simulate(spec; condition = 100:500, n_initial = 5, rng = StableRNG(1))
        @test state.cumulative_cases in 100:500

        # show renders the β form
        @test occursin(
            "β=",
            repr(HomogeneousProcess(; transmission_rate = 2.0, population_size = 10))
        )
    end

    @testset "max_time ends the pool at that time" begin
        prog = sir(1.0)
        spec = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = 500);
            progression = prog
        )
        full = simulate(spec; n_initial = 3, rng = StableRNG(4))
        # Honoured, so no warning; the cut run matches the full run up to 2.
        cut = @test_logs simulate(spec; n_initial = 3, max_time = 2.0, rng = StableRNG(4))
        by(state, t) = [is_infected(i) && i.infection_time <= t for i in individuals(state)]
        @test is_infected.(individuals(cut)) == by(full, 2.0)
        @test count(is_infected, individuals(cut)) < count(is_infected, individuals(full))
        # The pool ran to extinction on its own, but the cut run was stopped
        # with candidates still pending, so only the full run is extinct.
        @test is_extinct(full)
        @test !is_extinct(cut)

        # A window that never closes is sampled only up to the time limit, and the
        # contacts it leaves beyond it still make the cut run unfinished. Once
        # everyone is infected nothing is left to reach, and the run is extinct.
        si = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = 500);
            progression = Transition[]
        )
        si_cut = simulate(si; n_initial = 3, max_time = 1.0, rng = StableRNG(4))
        @test !is_extinct(si_cut)
        @test all(i -> !is_infected(i) || i.infection_time <= 1.0, individuals(si_cut))
        si_all = simulate(si; n_initial = 3, max_time = 100.0, rng = StableRNG(4))
        @test count(is_infected, individuals(si_all)) == 500
        @test is_extinct(si_all)
    end

    @testset "a cut group still reinfectable is not reported extinct" begin
        # A cut group whose sole member has already settled is waiting on
        # their own `susceptible_again_time`, not on susceptibility (which
        # stays > 0 throughout), so it is still reachable once the
        # progression reinfects and their draw gave them a finite wait.
        m = EpiBranch.MassAction(
            [[1]], Dict(1 => 1), reshape([1.0], 1, 1), [1.0], reshape([true], 1, 1),
            Tuple{Int, Float64}[], nothing, :infection
        )
        waiting = Individual(; id = 1)
        waiting.state[:susceptible_again_time] = 5.0
        race(ind, reinfects) = (;
            processed = [true], pos = Dict(1 => 1),
            state = PeopleOnlyState(Dict(1 => ind)), reinfects,
        )
        @test EpiBranch._pending_beyond(m, race(waiting, true))
        @test !EpiBranch._pending_beyond(m, race(waiting, false))
        # A settled member whose own draw never let them wane stays immune
        # for good (`susceptible_again_time == Inf`), so they are not
        # pending even though the progression reinfects in general.
        @test !EpiBranch._pending_beyond(m, race(Individual(; id = 1), true))
    end

    @testset "termination controls on the fixed pool" begin
        prog = sir(1.0)
        spec = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = 200);
            progression = prog
        )
        # An explicit, non-default max_cases now caps the pool, with no
        # warning that it had no effect.
        capped = @test_logs simulate(spec; n_initial = 3, max_cases = 50, rng = StableRNG(1))
        @test capped.cumulative_cases == 50
        @test !is_extinct(capped)
        # No termination keyword set → no warning, and the run still goes to
        # extinction or `max_time` as before.
        @test_logs simulate(spec; n_initial = 3, rng = StableRNG(1))
        # Extinction and MaxTime are both honoured, so neither warns.
        @test_logs simulate(
            spec; n_initial = 3,
            stopping_rules = [Extinction(), MaxTime(2.0)], rng = StableRNG(1)
        )
        # The trait itself: whether the max_cases/max_generations keyword
        # *defaults* apply out of the box. The pool leaves them off (an
        # explicit value still works, as above); a branching process applies
        # them either way.
        @test !EpiBranch.honours_termination_controls(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = 10)
        )
        @test EpiBranch.honours_termination_controls(
            BranchingProcess(Poisson(1.5), Exponential(2.0))
        )
    end

    @testset "uncovered terminal state warns" begin
        process = HomogeneousProcess(; transmission_rate = 2.0, population_size = 200)
        # `:censored` is a terminal transition `until` does not list, so a case
        # reaching it would never have its window closed: composing warns.
        censored = [
            Transition(:infectious; from = :infection, delay = 1.0),
            Transition(:recovered; from = :infectious, delay = 1.0, terminal = true),
            Transition(:censored; from = :infection, delay = 5.0, terminal = true),
        ]
        @test_logs (:warn, r":censored") match_mode = :any ModelSpec(
            process; progression = censored
        )
        # Listing the extra terminal state in `until` silences the warning.
        covered = HomogeneousProcess(;
            transmission_rate = 2.0, population_size = 200,
            until = (:recovered, :died, :isolated, :censored)
        )
        @test_logs ModelSpec(covered; progression = censored)
        # No custom terminal transition beyond the defaults → no warning.
        prog = sir(1.0)
        @test_logs ModelSpec(process; progression = prog)
        # A window that only opens once a case reaches a terminal state (e.g.
        # a post-mortem pool with `from = :died`) is not warned about for
        # missing that same state from `until`.
        died = [
            Transition(:recovered; from = :infection, delay = 1.0, terminal = true),
            Transition(:died; from = :infection, delay = 2.0, terminal = true),
        ]
        after_death = HomogeneousProcess(;
            transmission_rate = 2.0,
            population_size = 200, from = :died, until = (:recovered,)
        )
        @test_logs ModelSpec(after_death; progression = died)
        # `Death`/`Recovery` are only covered by the *default* `until`; narrow
        # it and the check must still see them, not exempt them permanently.
        narrowed = HomogeneousProcess(;
            transmission_rate = 2.0,
            population_size = 200, until = (:isolated,)
        )
        @test_logs (:warn, r":recovered") match_mode = :any ModelSpec(
            narrowed; progression = [Recovery(delay = Exponential(5.0))]
        )
        @test_logs (:warn, r":died") match_mode = :any ModelSpec(
            narrowed; progression = [Death(delay = Exponential(5.0), probability = 0.3)]
        )
        # The default `until` covers both without a warning.
        @test_logs ModelSpec(
            process;
            progression = [
                Recovery(delay = Exponential(5.0)),
                Death(delay = Exponential(5.0), probability = 0.3),
            ]
        )
        # A terminal transition defined outside the package (`LostToFollowUp`)
        # is checked the same way once it declares `terminal_target`: missing
        # from `until` warns, and adding it silences the warning.
        lost = [
            Transition(:recovered; from = :infection, delay = 1.0, terminal = true),
            LostToFollowUp(),
        ]
        @test_logs (:warn, r":lost") match_mode = :any ModelSpec(
            process; progression = lost
        )
        covered_lost = HomogeneousProcess(;
            transmission_rate = 2.0, population_size = 200,
            until = (:recovered, :died, :isolated, :lost)
        )
        @test_logs ModelSpec(covered_lost; progression = lost)
    end

    @testset "A settled member is offered again once immunity has waned" begin
        model = ModelSpec(
            HomogeneousProcess(; transmission_rate = 5.0, population_size = 30);
            progression = [
                Transition(:recovered; from = :infection, delay = 1.0),
                Transition(:susceptible_again; from = :recovered, delay = 0.5),
            ]
        )
        state = simulate(model; n_initial = 1, max_time = 50.0, rng = MersenneTwister(1))
        @test any(ind -> !isempty(ind.episodes), individuals(state))
    end
end

@testset "Tracing and ring vaccination act on the contacts a mass-action case drew" begin
    attrs = clinical_presentation(incubation_period = LogNormal(1.0, 0.3))
    pool = HomogeneousProcess(; transmission_rate = 0.5, population_size = 200)
    mixed = MixingProcess(;
        population = Population([100, 100]), mixing_by = (:band,),
        mixing = FrequencyDependent([0.25 0.25; 0.25 0.25])
    )
    progression = [Transition(:recovered; rate = 0.2, terminal = true)]
    ct = ContactTracing(OnIsolation(), 1.0, 0.0, Quarantine(duration = 14.0))
    iso = Isolation(delay = 1.0, duration = Inf)
    @test EpiBranch.supplies_contacts(pool)
    @test EpiBranch.supplies_contacts(mixed)
    for process in (pool, mixed)
        spec = ModelSpec(
            process; progression, attributes = attrs, interventions = [iso, ct]
        )
        state = @test_logs simulate(spec; n_initial = 5, rng = StableRNG(1))
        traced = filter(is_traced, EpiBranch.individuals(state))
        @test !isempty(traced)
        @test all(ind -> is_quarantined(ind) || is_infected(ind), traced)
    end
    # Tracing contacts cuts onward spread below isolation alone.
    sizes(ivs) = [
        count(
            is_infected, EpiBranch.individuals(
                simulate(
                    ModelSpec(
                        pool; progression, attributes = attrs, interventions = ivs
                    ); n_initial = 5, rng = StableRNG(s)
                )
            )
        )
            for s in 1:20
    ]
    @test sum(sizes([iso, ct])) < sum(sizes([iso]))
    # Ring vaccination reaches contacts too.
    state = simulate(
        ModelSpec(
            pool; progression, attributes = attrs,
            interventions = [iso, ct, RingVaccination(leaky_efficacy = 0.8)]
        ); n_initial = 5, rng = StableRNG(1)
    )
    @test any(ind -> is_vaccinated(ind), EpiBranch.individuals(state))
    # Contacts are recorded only for an intervention that reads them.
    @test !EpiBranch._reads_contacts(iso)
    @test EpiBranch._reads_contacts(ct)
    @test EpiBranch._reads_contacts(RingVaccination(leaky_efficacy = 0.8))
    @test_logs simulate(
        ModelSpec(pool; progression, attributes = attrs, interventions = [iso]);
        n_initial = 5, rng = StableRNG(1)
    )
end

@testset "n_initial = 0 starts with no index case" begin
    infected(s) = count(i -> isfinite(i.infection_time), s.individuals)
    rec = [Transition(:recovered; from = :infection, delay = Exponential(10.0), terminal = true)]
    intro = IntroducedCases(; times = [1.0, 2.0])
    models = (
        HomogeneousProcess(;
            transmission_rate = 0.1, population_size = 100, introductions = intro
        ),
        MixingProcess(;
            population_size = 100, rate = (from, to) -> 0.1 / 100, introductions = intro
        ),
    )
    for m in models
        spec = ModelSpec(m; progression = rec)
        for s in 1:5
            a = simulate(spec; n_initial = 0, max_time = 20.0, rng = StableRNG(s))
            b = simulate(spec; initial_cases = Int[], max_time = 20.0, rng = StableRNG(s))
            @test infected(a) == infected(b) >= 2
            @test all(i -> i.infection_time >= 1.0, filter(i -> isfinite(i.infection_time), a.individuals))
        end
        @test_throws ArgumentError simulate(spec; n_initial = -1, rng = StableRNG(1))
    end
end

@testset "contacts under a calendar match inverting every draw" begin
    kernel(rate, calendar, open) =
        EpiBranch._CalendarScaledKernel(Exponential(inv(rate)), calendar, open)
    state = simulate(
        ModelSpec(
            HomogeneousProcess(transmission_rate = 0.5, population_size = 60);
            attributes = (rng, ind) -> (ind.susceptibility = ind.id % 7 == 0 ? 0.0 : rand(rng)),
            progression = [Transition(:recovered; from = :infection, delay = 1.0, terminal = true)]
        );
        n_initial = 1, max_time = 0.1, rng = StableRNG(1)
    )
    people = 1:60
    peak(t) = 20 <= t < 20.5 ? 10.0 : 0.5
    cases = [
        (calendar, open, window)
            for calendar in (t -> 1 + 0.7 * sin(2t), t -> 2.0 < t < 3.0 ? 0.0 : 1.3, t -> exp(-t / 3))
            for (open, window) in ((0.0, 0.5), (1.5, 1.0), (0.7, 6.0))
    ]
    # One integral over these windows misses the peak.
    push!(cases, (peak, 9.2, 14.455), (peak, 9.0, 14.5))
    rate = 0.1
    for (calendar, open, window) in cases, seed in 1:3, in_step in (false, true)
        contacts = Tuple{Int, Float64}[]
        EpiBranch._sample_contacts!(
            contacts, state, people, rate, rate, true, open, window, calendar,
            StableRNG(hash(seed)); in_step
        )
        rng = StableRNG(hash(seed))
        expected = Tuple{Int, Float64}[]
        for id in people
            r = rate * EpiBranch.individuals(state)[id].susceptibility
            r > 0 || continue
            dt = rand(rng, kernel(r, calendar, open))
            dt <= window && push!(expected, (id, open + dt))
        end
        @test contacts == expected
    end
end
