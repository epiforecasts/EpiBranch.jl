# The within-household final size and the household-level offspring law.
#
# The Markovian household (exponential contact interval, exponential infectious
# window) is resolved twice by independent routes: Ball's final-size recursion
# for the mean, and a Markov-chain recursion for the whole offspring law. Most
# of these tests check the two against each other, with the simulator as a
# third opinion.

# Each household's total infectious time in a run whose cases are infectious
# from infection to recovery.
function person_time_by_household(state, n_households)
    person_time = zeros(n_households)
    for ind in individuals(state)
        is_infected(ind) || continue
        person_time[ind.state[:household]] += ind.state[:recovered_time] -
            ind.infection_time
    end
    return person_time
end

# A custom clinical transition that records a death one day after infection,
# closing the infectious window through its `:died_time` key alone.
struct DeathAfterOneDay <: EpiBranch.AbstractClinicalTransition end
function EpiBranch.initialise_individual!(::DeathAfterOneDay, ind, state)
    ind.state[:died_time] = Inf
    return nothing
end
function EpiBranch.resolve_individual!(::DeathAfterOneDay, ind, state)
    ind.state[:died_time] = ind.infection_time + 1.0
    return nothing
end

# A custom intervention that removes a case for a short, lapsing stretch
# under a key of its own, without declaring it through `removal_gap_host_times`
# or `removal_gap_host_times_withdrawn`.
struct _ForgetfulRemoval <: EpiBranch.AbstractIntervention end
function EpiBranch.resolve_individual!(::_ForgetfulRemoval, ind, state)
    EpiBranch.record_removal!(
        ind, ind.infection_time + 0.1, ind.infection_time + 0.2;
        key = :_scratch_forgotten_stretches
    )
    return nothing
end

@testset "household_final_size" begin
    β, γ = 0.5, 1 / 4

    @testset "one susceptible: the index's escape probability" begin
        # The single susceptible escapes with the window's Laplace transform at
        # the kernel rate, E[exp(-βL)] = γ/(γ+β) for an exponential window.
        d = household_final_size(2, Exponential(1 / β), Exponential(1 / γ))
        @test support(d) == [1, 2]
        @test probs(d)[1] ≈ γ / (γ + β)

        # A fixed window leaves the plain escape probability.
        d = household_final_size(2, Exponential(1 / β), 6.0)
        @test probs(d)[1] ≈ exp(-β * 6.0)
    end

    @testset "a fixed window is the Reed-Frost household model" begin
        # With a fixed window every case escapes a given susceptible with the
        # same probability q, which is the chain-binomial model: from one index
        # among two susceptibles the final sizes are q², 2q²(1-q), (1-q)²(1+2q).
        L = 4.0
        q = exp(-β * L)
        d = household_final_size(3, Exponential(1 / β), L)
        @test probs(d) ≈ [q^2, 2 * q^2 * (1 - q), (1 - q)^2 * (1 + 2q)]
    end

    @testset "the quadrature route matches the closed form" begin
        # Gamma(1, θ) is Exponential(θ) in law but not in type, so it integrates
        # the escape probability numerically instead of taking the closed form.
        exact = household_final_size(5, Exponential(1 / β), Exponential(1 / γ))
        numeric = household_final_size(5, Exponential(1 / β), Gamma(1, 1 / γ))
        @test probs(exact) ≈ probs(numeric)
    end

    @testset "degenerate households and invalid arguments" begin
        @test probs(household_final_size(1, Exponential(2.0), 1.0)) == [1.0]
        d = household_final_size(3, Exponential(2.0), 1.0; n_initial = 3)
        @test support(d) == [3]
        @test_throws ArgumentError household_final_size(0, Exponential(2.0), 1.0)
        @test_throws ArgumentError household_final_size(
            3, Exponential(2.0), 1.0; n_initial = 4
        )
    end

    @testset "a large household does not overflow" begin
        # A near-certain outbreak in a 100-person household: the final size is
        # the whole household or close to it.
        d = household_final_size(100, Weibull(1.5, 30.0), 6.0)
        @test all(>=(0), probs(d))
        @test sum(probs(d)) ≈ 1
        @test 99 < mean(d) <= 100
    end

    @testset "strong transmission does not underflow" begin
        # Escape probabilities this small underflow when raised to a power, so
        # the recursion must not divide by them.
        d = household_final_size(12, Exponential(0.5), 14.0)
        @test all(isfinite, probs(d))
        @test sum(probs(d)) ≈ 1
        @test pdf(d, 12) ≈ 1
        d = household_final_size(4, Exponential(0.1), 1_000.0)
        @test probs(d) ≈ [0.0, 0.0, 0.0, 1.0]
    end

    @testset "weak transmission in a large household keeps its accuracy" begin
        # Escape probabilities close to 1 make the recursion cancel badly in
        # Float64 for a household of 40; the pmf must still be a distribution
        # and agree with the chain-binomial means it approximates.
        d = household_final_size(40, Exponential(50.0), 1.0)
        @test all(>=(0), probs(d))
        @test sum(probs(d)) ≈ 1
        # For a fixed window this is Reed-Frost, whose final size can be
        # simulated generation by generation.
        q = exp(-1.0 / 50.0)
        rng = StableRNG(31)
        simulated = mean(1:20_000) do _
            susceptible, infective, total = 39, 1, 1
            while infective > 0 && susceptible > 0
                infective = rand(rng, Binomial(susceptible, 1 - q^infective))
                susceptible -= infective
                total += infective
            end
            total
        end
        @test mean(d) ≈ simulated rtol = 0.02
    end

    @testset "the recursion matches simulated households" begin
        n = 5
        model = ModelSpec(
            HouseholdProcess(fill(n, 20_000), Exponential(1 / β));
            progression = [
                Transition(
                    :recovered; from = :infection, rate = γ,
                    terminal = true
                ),
            ]
        )
        state = simulate(model; rng = StableRNG(1))
        sizes = zeros(Int, 20_000)
        for ind in individuals(state)
            is_infected(ind) && (sizes[ind.state[:household]] += 1)
        end
        simulated = [count(==(k), sizes) / length(sizes) for k in 1:n]
        exact = probs(household_final_size(n, Exponential(1 / β), Exponential(1 / γ)))
        @test maximum(abs, simulated .- exact) < 0.01
    end
end

struct _UndeclaredIntervention <: AbstractIntervention end
struct _DeclaredIntervention <: AbstractIntervention end
EpiBranch.gates_on_population_clock(::_DeclaredIntervention) = false

@testset "household_offspring" begin
    β, γ, λG = 0.5, 1 / 4, 0.15
    _markov(sizes::AbstractVector) = ModelSpec(
        HouseholdProcess(sizes, Exponential(1 / β));
        progression = [
            Transition(
                :recovered; from = :infection, rate = γ,
                terminal = true
            ),
        ]
    )
    _markov(n::Integer) = _markov(fill(n, 10))

    @testset "a household of one is the lone case's own offspring law" begin
        # With nobody to infect at home, the community contacts of a single case
        # are the Poisson events before its exponential window closes, which is
        # geometric with success probability γ/(γ+λG).
        o = household_offspring(_markov(1); global_rate = λG)
        law = household_offspring_law(o)
        p = γ / (γ + λG)
        @test probs(law)[1:5] ≈ [p * (1 - p)^k for k in 0:4]
        @test reproduction_number(o) ≈ λG / γ
    end

    @testset "R* is the community rate times the mean infectious person-time" begin
        n = 5
        o = household_offspring(_markov(n); global_rate = λG)
        final_size = household_final_size(n, Exponential(1 / β), Exponential(1 / γ))
        # A case's own window does not bear on whether it was infected, so the
        # mean total person-time is the mean final size times the mean window.
        @test reproduction_number(o) ≈ λG * mean(final_size) / γ
        # The offspring law is built from the same household epidemic, so its
        # mean agrees with R* up to the tail left outside the support.
        @test mean(household_offspring_law(o)) ≈ reproduction_number(o) rtol = 1.0e-6
    end

    @testset "the simulated route matches the exact one" begin
        # A Gamma(1, θ) window is an exponential window of a different type, so
        # the household epidemic is simulated rather than solved.
        n = 5
        exact = household_offspring(_markov(n); global_rate = λG)
        simulated = household_offspring(
            ModelSpec(
                HouseholdProcess(fill(n, 10), Exponential(1 / β));
                progression = [
                    Transition(
                        :recovered; from = :infection,
                        delay = Gamma(1, 1 / γ), terminal = true
                    ),
                ]
            );
            global_rate = λG, n_samples = 20_000, rng = StableRNG(7)
        )
        pe = probs(household_offspring_law(exact))
        ps = probs(household_offspring_law(simulated))
        @test maximum(abs, pe[1:20] .- ps[1:20]) < 0.01
        # The mean comes from the same closed form on both routes, because the
        # window law is still one delay of the progression.
        @test reproduction_number(simulated) ≈ reproduction_number(exact)
        @test extinction_probability(simulated) ≈ extinction_probability(exact) atol = 0.01
    end

    @testset "transmission_traits are honoured on the exact paths" begin
        # A susceptibility multiplier scales the within-household kernel's rate
        # for every pair alike, so the reference final size is the one an
        # unmodified kernel at the scaled rate would give.
        n, s = 4, 0.5
        traits = transmission_traits(susceptibility = s)
        reference = household_final_size(n, Exponential(1 / (β * s)), Exponential(1 / γ))
        r_reference = λG * mean(reference) / γ

        spec(window) = ModelSpec(
            HouseholdProcess(fill(n, 10), Exponential(1 / β));
            progression = [
                Transition(:recovered; from = :infection, delay = window, terminal = true),
            ],
            attributes = traits
        )

        # An exponential kernel and window would otherwise take the exact
        # Markov recursion, which cannot read a trait.
        exact_shape = household_offspring(
            spec(Exponential(1 / γ)); global_rate = λG,
            n_samples = 20_000, rng = StableRNG(11)
        )
        @test reproduction_number(exact_shape) ≈ r_reference rtol = 0.03

        # A Gamma(1, θ) window already takes the simulated route; only the
        # exact-mean override needs to stop overwriting its result.
        gamma_window = household_offspring(
            spec(Gamma(1.0, 1 / γ)); global_rate = λG,
            n_samples = 20_000, rng = StableRNG(11)
        )
        @test reproduction_number(gamma_window) ≈ r_reference rtol = 0.03
        @test only(gamma_window.means) ≈ mean(only(gamma_window.laws)) rtol = 1.0e-6
    end

    @testset "contacts reach households in proportion to their size" begin
        sizes = [fill(2, 300); fill(4, 500); fill(6, 200)]
        o = household_offspring(_markov(sizes); global_rate = λG)
        @test o.sizes == [2, 4, 6]
        people = [2 * 300, 4 * 500, 6 * 200]
        @test o.mixing ≈ people ./ sum(people)
        # R* is the size-biased average of the per-size means, and it sits
        # between the smallest and largest household's own reproduction number.
        @test reproduction_number(o) ≈ sum(o.mixing .* o.means)
        @test o.means[1] < reproduction_number(o) < o.means[3]
        # A bigger household makes more onward infections, so its line is the
        # least likely to die out.
        q = extinction_probability(o)
        @test issorted(q; rev = true)
        @test all(0 .< q .< 1)
    end

    @testset "extinction solves the fixed point it is defined by" begin
        sizes = [fill(3, 100); fill(7, 100)]
        o = household_offspring(_markov(sizes); global_rate = λG)
        q = extinction_probability(o)
        s = sum(o.mixing .* q)
        pgf = EpiHouseholds._pgf
        @test s ≈ sum(o.mixing[i] * pgf(o.laws[i], s) for i in eachindex(o.laws)) atol = 1.0e-8
        @test all(q[i] ≈ pgf(o.laws[i], s) for i in eachindex(q))
        @test epidemic_probability(o) ≈ 1 .- q
    end

    @testset "a subcritical process is certain to die out" begin
        o = household_offspring(_markov(4); global_rate = 0.005)
        @test reproduction_number(o) < 1
        @test extinction_probability(o) == [1.0]
    end

    @testset "extinction warns when the iteration stops unconverged" begin
        o = household_offspring(_markov(4); global_rate = 0.15)
        @test reproduction_number(o) > 1
        @test_logs (:warn, r"without converging") extinction_probability(o; max_iter = 3)
        @test_logs extinction_probability(o)
    end

    @testset "isolation shortens the window and lowers R*" begin
        prog = [
            Transition(:onset; from = :infection, delay = 0.5),
            Transition(:recovered; from = :infection, rate = γ, terminal = true),
        ]
        process() = HouseholdProcess(fill(5, 10), Exponential(1 / β))
        plain = ModelSpec(process(); progression = prog)
        isolated = ModelSpec(
            process(); progression = prog,
            interventions = [
                Isolation(
                    delay = Exponential(1.0),
                    eligibility = AllCases(), duration = Inf
                ),
            ]
        )
        base = household_offspring(
            plain; global_rate = λG, n_samples = 5_000,
            rng = StableRNG(3)
        )
        with_isolation = household_offspring(
            isolated; global_rate = λG,
            n_samples = 5_000, rng = StableRNG(3)
        )
        # Isolation removes a case from the household, so it cuts both the
        # community contacts it makes and the household members it infects.
        @test reproduction_number(with_isolation) < reproduction_number(base) / 2
        @test extinction_probability(with_isolation) == [1.0]
    end

    @testset "a finite isolation duration still cuts the community person-time" begin
        # A removal that lapses does not close the infectious window; it blocks
        # the isolated stretch per contact instead. The person-time the
        # offspring law reads has to leave that stretch out itself.
        prog = [
            Transition(:onset; from = :infection, delay = 1.0),
            Transition(:recovered; from = :infection, delay = 6.0, terminal = true),
        ]
        process() = HouseholdProcess(fill(4, 300), Weibull(1.5, 3.0))
        none = ModelSpec(process(); progression = [prog[2]])
        isolated(duration) = ModelSpec(
            process(); progression = prog,
            interventions = [
                Isolation(
                    delay = Exponential(1.0),
                    eligibility = AllCases(), duration = duration
                ),
            ]
        )
        rstar(spec) = reproduction_number(
            household_offspring(spec; global_rate = 0.1, rng = StableRNG(7))
        )
        r_none = rstar(none)
        r_inf = rstar(isolated(Inf))
        # Isolation starting around day two and lasting seven days outlasts a
        # case's six-day infectious period, leaving the same community
        # person-time as one that never lapses.
        @test rstar(isolated(7.0)) ≈ r_inf rtol = 0.05
        # A duration that releases the case well inside its infectious period
        # blocks only part of it: R* then sits strictly between no isolation
        # and one that lasts the rest of the case's infectious period.
        r_short = rstar(isolated(1.0))
        @test r_inf < r_short < r_none
    end

    @testset "leaky isolation only partially cuts the community person-time" begin
        # With `post_isolation_transmission` between 0 and 1 the case keeps
        # transmitting at a reduced rate while isolated, so the person-time
        # the offspring law reads should fall only partway between no
        # isolation and perfect isolation, weighted by the fraction blocked.
        prog = [
            Transition(:onset; from = :infection, delay = 1.0),
            Transition(:recovered; from = :infection, delay = 6.0, terminal = true),
        ]
        process() = HouseholdProcess(fill(4, 300), Weibull(1.5, 3.0))
        isolated(eps) = ModelSpec(
            process(); progression = prog,
            interventions = [
                Isolation(
                    delay = Exponential(1.0),
                    eligibility = AllCases(), duration = Inf,
                    post_isolation_transmission = eps
                ),
            ]
        )
        rstar(spec) = reproduction_number(
            household_offspring(spec; global_rate = 0.1, rng = StableRNG(7))
        )
        r_none = rstar(isolated(1.0))
        r_perfect = rstar(isolated(0.0))
        r_leaky = rstar(isolated(0.5))
        @test r_perfect < r_leaky < r_none
        # Roughly halfway between the two extremes rather than close to
        # either: leaving the leaky stretch out entirely would put it near
        # `r_none`, and subtracting it in full would put it near `r_perfect`.
        midpoint = (r_perfect + r_none) / 2
        @test r_leaky ≈ midpoint rtol = 0.2
    end

    @testset "a post-exposure ring dose aborts cases without leaving their window open" begin
        # An abort undoes the recovery transition, so an aborted case's
        # `recovered_time` reads `Inf` even though the progression has a
        # terminal transition every other case reaches: the window has to
        # close the same way the race inside the simulator does, through a
        # post-exposure abort as well as the `until` states.
        spec = ModelSpec(
            HouseholdProcess(fill(4, 50), Exponential(1 / β));
            progression = [
                Transition(:recovered; from = :infection, rate = γ, terminal = true),
            ],
            interventions = [
                Isolation(
                    delay = Exponential(1.0),
                    eligibility = AllCases(), duration = Inf
                ),
                ContactTracing(
                    probability = 1.0, delay = Exponential(0.5),
                    action = FlagOnly()
                ),
                RingVaccination(efficacy = 0.0, post_exposure_efficacy = 1.0),
            ],
            attributes = clinical_presentation(incubation_period = LogNormal(1.5, 0.5))
        )
        o = household_offspring(spec; global_rate = λG, n_samples = 500, rng = StableRNG(1))
        @test reproduction_number(o) >= 0.0
    end

    @testset "two leaky isolations sharing a key cannot be reconciled" begin
        # Both components here record under the reserved
        # `REMOVAL_STRETCHES_KEY`, so their stretches merge before
        # `household_offspring` ever sees them. There is then no way to tell
        # how much of the merged stretch each one's fraction should apply to.
        prog = [
            Transition(:onset; from = :infection, delay = 1.0),
            Transition(:recovered; from = :infection, delay = 6.0, terminal = true),
        ]
        process = HouseholdProcess(fill(4, 10), Weibull(1.5, 3.0))
        spec = ModelSpec(
            process; progression = prog,
            interventions = [
                Isolation(
                    delay = Exponential(1.0),
                    eligibility = AllCases(), duration = Inf,
                    post_isolation_transmission = 0.5
                ),
                Isolation(
                    delay = Exponential(1.0),
                    eligibility = AllCases(), duration = Inf,
                    post_isolation_transmission = 0.2
                ),
            ]
        )
        @test_throws ArgumentError household_offspring(
            spec; global_rate = 0.1, rng = StableRNG(7)
        )
    end

    @testset "a removal recorded under an undeclared key is not silently dropped" begin
        prog = [
            Transition(:onset; from = :infection, delay = 0.5),
            Transition(:recovered; from = :infection, rate = γ, terminal = true),
        ]
        spec = ModelSpec(
            HouseholdProcess(fill(5, 10), Exponential(1 / β)); progression = prog,
            interventions = [_ForgetfulRemoval()]
        )
        @test_throws ArgumentError household_offspring(
            spec; global_rate = λG, n_samples = 100, rng = StableRNG(3)
        )
    end

    @testset "a quarantine's shared removal key is not double-counted" begin
        # `ContactTracing`'s `Quarantine` always records its own key and,
        # through `set_isolated!`, the identical stretch under the default key
        # too. Summing each key's blocked duration apart would take the same
        # four days out twice; merging the keys that share a fraction takes
        # it out once.
        ind = Individual(id = 1)
        for key in (EpiBranch.REMOVAL_STRETCHES_KEY, EpiBranch.QUARANTINE_STRETCHES_KEY)
            EpiBranch.record_removal!(ind, 2.0, 6.0; key)
        end
        gap_fractions = [
            EpiBranch.REMOVAL_STRETCHES_KEY => 1.0,
            EpiBranch.QUARANTINE_STRETCHES_KEY => 1.0,
        ]
        @test EpiHouseholds._removal_gap_duration(ind, gap_fractions, 0.0, 10.0) == 4.0
    end

    @testset "overlapping stretches at different fractions are not double-counted" begin
        # A leaky isolation (blocking half of transmission) overlaps a
        # full-block quarantine for four days. The quarantine alone already
        # blocks all four days, so the overlap must not add the isolation's
        # own half on top of it.
        ind = Individual(id = 1)
        EpiBranch.record_removal!(ind, 3.0, 10.0; key = EpiBranch.REMOVAL_STRETCHES_KEY)
        EpiBranch.record_removal!(ind, 6.0, 14.0; key = EpiBranch.QUARANTINE_STRETCHES_KEY)
        gap_fractions = [
            EpiBranch.REMOVAL_STRETCHES_KEY => 0.5,
            EpiBranch.QUARANTINE_STRETCHES_KEY => 1.0,
        ]
        @test EpiHouseholds._removal_gap_duration(ind, gap_fractions, 0.0, 20.0) == 9.5
    end

    @testset "cases that never become infectious make no contacts" begin
        # A household of one isolates the window: R* is the community rate times
        # the lone case's mean infectious time, zero for a case that recovers
        # before its latent period ends or never becomes infectious.
        latent, recovery = Gamma(2, 2.0), Gamma(3, 2.0)
        seir = ModelSpec(
            HouseholdProcess(fill(1, 10), Exponential(1 / β));
            progression = [
                Transition(:infectious; from = :infection, delay = latent),
                Transition(
                    :recovered; from = :infection, delay = recovery,
                    terminal = true
                ),
            ]
        )
        o = household_offspring(
            seir; global_rate = λG, n_samples = 50_000,
            rng = StableRNG(11)
        )
        rng = StableRNG(12)
        expected = mean(
            max(rand(rng, recovery) - rand(rng, latent), 0.0)
                for _ in 1:200_000
        )
        @test reproduction_number(o) ≈ λG * expected rtol = 0.03

        p = 0.7
        gated(n) = ModelSpec(
            HouseholdProcess(fill(n, 10), Exponential(1 / β));
            progression = [
                Transition(:infectious; from = :infection, delay = 1.0, probability = p),
                Transition(:recovered; from = :infectious, rate = γ, terminal = true),
            ]
        )
        o = household_offspring(
            gated(1); global_rate = λG, n_samples = 50_000,
            rng = StableRNG(13)
        )
        @test reproduction_number(o) ≈ p * λG / γ rtol = 0.03
        # A gate leaves some cases without the window, so the mean cannot be read
        # off the final size and the window law.
        @test EpiHouseholds._window_length_law(gated(4)) === nothing
        gated_four = household_offspring(
            gated(4); global_rate = λG, n_samples = 20_000,
            rng = StableRNG(14)
        )
        @test reproduction_number(gated_four) < reproduction_number(
            household_offspring(_markov(4); global_rate = λG)
        )
    end

    @testset "a custom transition that closes the window is simulated" begin
        # The window law cannot see what a custom transition writes, so the
        # derivation must simulate and let the window close where the model does.
        progression = EpiBranch.AbstractClinicalTransition[
            Transition(:recovered; from = :infection, rate = γ, terminal = true),
            DeathAfterOneDay(),
        ]
        model(n_households) = ModelSpec(
            HouseholdProcess(fill(4, n_households), Exponential(2.0)); progression
        )
        @test EpiHouseholds._window_length_law(model(10)) === nothing
        o = household_offspring(
            model(10); global_rate = λG, n_samples = 20_000,
            rng = StableRNG(51)
        )
        state = simulate(model(20_000); rng = StableRNG(52))
        person_time = sum(
            min(ind.state[:recovered_time], ind.state[:died_time]) - ind.infection_time
                for ind in individuals(state) if is_infected(ind)
        )
        @test reproduction_number(o) ≈ λG * person_time / 20_000 rtol = 0.03
    end

    @testset "invalid arguments" begin
        @test_throws ArgumentError household_offspring(_markov(4); global_rate = 0.0)
        @test_throws ArgumentError household_offspring(
            _markov(4); global_rate = λG,
            n_samples = 0
        )
        # Community introductions would seed a household with more than the one
        # index case a newly infected household has.
        external = ModelSpec(
            HouseholdProcess(
                fill(4, 10), Exponential(1 / β);
                external_hazard = 0.01, obs_end = 30.0
            );
            progression = [
                Transition(
                    :recovered; from = :infection, rate = γ,
                    terminal = true
                ),
            ]
        )
        @test_throws ArgumentError household_offspring(external; global_rate = λG)
        # A gate on the population's clock or case count has no counterpart when
        # every household starts its own epidemic.
        scheduled = ModelSpec(
            HouseholdProcess(fill(4, 10), Exponential(1 / β));
            progression = [
                Transition(:onset; from = :infection, delay = 0.5),
                Transition(:recovered; from = :infection, rate = γ, terminal = true),
            ],
            interventions = [
                Scheduled(
                    Isolation(
                        delay = Exponential(1.0),
                        eligibility = AllCases(), duration = Inf
                    ); start_after_cases = 10
                ),
            ]
        )
        @test_throws ArgumentError household_offspring(scheduled; global_rate = λG)
        # The refusal sees through wrappers and covers a capacity budget.
        iso = Isolation(
            delay = Exponential(1.0),
            eligibility = AllCases(), duration = Inf
        )
        for iv in (
                OnRoutes(Scheduled(iso; start_time = 10.0), (:transmission,)),
                CapacityConstrained(Scheduled(iso; start_time = 10.0); budget_per_period = 5, period = 7.0),
                CapacityConstrained(iso; budget_per_period = 5, period = 7.0),
                HeldCapacity(iso; capacity = 2),
            )
            wrapped = ModelSpec(
                HouseholdProcess(fill(4, 10), Exponential(1 / β));
                progression = scheduled.progression, interventions = [iv]
            )
            @test_throws ArgumentError household_offspring(wrapped; global_rate = λG)
        end
        @test EpiBranch.gates_on_population_clock(OnRoutes(iso, (:transmission,))) == false
        @test EpiBranch.gates_on_population_clock(_UndeclaredIntervention())
        @test !EpiBranch.gates_on_population_clock(_DeclaredIntervention())
        undeclared = ModelSpec(
            HouseholdProcess(fill(4, 10), Exponential(1 / β));
            progression = scheduled.progression, interventions = [_UndeclaredIntervention()]
        )
        @test_throws ArgumentError household_offspring(undeclared; global_rate = λG)
        o = household_offspring(_markov(4); global_rate = λG)
        @test_throws ArgumentError household_offspring_law(o, 5)
        @test household_offspring_law(o, 4) === o.laws[1]
    end

    @testset "a covariate kernel that does not vary is the shared kernel" begin
        sizes = [fill(2, 30); fill(4, 50); fill(6, 20)]
        shared = household_offspring(_markov(sizes); global_rate = λG)
        covariate = household_offspring(
            ModelSpec(
                HouseholdProcess(sizes, (i, j) -> Exponential(1 / β));
                progression = _markov(sizes).progression
            );
            global_rate = λG, n_samples = 60_000, rng = StableRNG(21)
        )
        # Every household of a size has the same kernels, so size is the type.
        @test covariate.sizes == shared.sizes
        @test covariate.households == shared.households
        @test covariate.mixing ≈ shared.mixing
        for n in (2, 4, 6)
            pc = probs(household_offspring_law(covariate, n))
            ps = probs(household_offspring_law(shared, n))
            k = min(length(pc), length(ps), 15)
            @test maximum(abs, pc[1:k] .- ps[1:k]) < 0.015
        end
        @test reproduction_number(covariate) ≈ reproduction_number(shared) rtol = 0.03
        @test extinction_probability(covariate) ≈ extinction_probability(shared) atol = 0.02
    end

    @testset "a covariate kernel follows each household's own members" begin
        # Odd-numbered households transmit fast and even-numbered ones slowly, and
        # households of three and five alternate, so there are four types. The
        # offspring law is checked against the model's own simulator run on the
        # model's own individuals: each household's community contacts are
        # Poisson over its members' infectious time, and a contact reaches a
        # household in proportion to its size.
        sizes = repeat([3, 5, 5, 3], 25)
        household_of = reduce(vcat, [fill(h, n) for (h, n) in enumerate(sizes)])
        fast(i) = isodd(household_of[i])
        kernel = (i, j) -> Exponential(fast(i) ? 1.0 : 10.0)
        model = ModelSpec(
            HouseholdProcess(sizes, kernel);
            progression = [
                Transition(
                    :recovered; from = :infection, rate = γ,
                    terminal = true
                ),
            ]
        )
        o = household_offspring(
            model; global_rate = λG, n_samples = 40_000,
            rng = StableRNG(22)
        )
        @test o.sizes == [3, 3, 5, 5]
        @test sort(reduce(vcat, o.households)) == 1:100
        @test all(allequal(isodd.(h)) && allequal(sizes[h]) for h in o.households)
        @test o.mixing ≈ [3 * 25, 3 * 25, 5 * 25, 5 * 25] ./ 400

        rng = StableRNG(23)
        counts = Int[]
        weights = Int[]
        for _ in 1:400
            person_time = person_time_by_household(simulate(model; rng), length(sizes))
            append!(counts, rand.(Ref(rng), Poisson.(λG .* person_time)))
            append!(weights, sizes)
        end
        direct = [sum(weights[counts .== k]) for k in 0:9] ./ sum(weights)
        law = probs(household_offspring_law(o))
        @test maximum(abs, law[1:10] .- direct) < 0.01
        @test reproduction_number(o) ≈ sum(weights .* counts) / sum(weights) rtol = 0.03
        # Of two households the same size, the fast one has the bigger outbreak,
        # so it is the less likely to start a chain that dies out.
        q = extinction_probability(o)
        for n in (3, 5)
            fast_type = findfirst(
                t -> o.sizes[t] == n && isodd(first(o.households[t])),
                eachindex(o.sizes)
            )
            slow_type = findfirst(
                t -> o.sizes[t] == n && iseven(first(o.households[t])),
                eachindex(o.sizes)
            )
            @test o.means[fast_type] > o.means[slow_type]
            @test q[fast_type] < q[slow_type]
        end
    end

    @testset "households are one type only if their kernels agree pair for pair" begin
        # Households of four in which the first member transmits fast, and in
        # every other household the second member too. Both patterns share the
        # first member's kernel, so only a pair-for-pair comparison separates
        # them.
        n_households = 200
        position(i) = (i - 1) % 4 + 1
        household(i) = (i - 1) ÷ 4 + 1
        fast(i) = position(i) == 1 || (iseven(household(i)) && position(i) == 2)
        model = ModelSpec(
            HouseholdProcess(
                fill(4, n_households),
                (i, j) -> Exponential(fast(i) ? 1.0 : 10.0)
            );
            progression = [
                Transition(
                    :recovered; from = :infection, rate = γ,
                    terminal = true
                ),
            ]
        )
        o = household_offspring(
            model; global_rate = λG, n_samples = 40_000,
            rng = StableRNG(24)
        )
        @test o.households == [collect(1:2:n_households), collect(2:2:n_households)]
        @test o.mixing ≈ [0.5, 0.5]
        @test o.means[2] > o.means[1]

        rng = StableRNG(25)
        person_time = zeros(2)
        for _ in 1:200
            by_household = person_time_by_household(simulate(model; rng), n_households)
            person_time .+= [sum(by_household[1:2:end]), sum(by_household[2:2:end])]
        end
        direct = λG .* person_time ./ (200 * n_households / 2)
        @test o.means ≈ direct rtol = 0.03
    end

    @testset "a covariate model's other layers see its own individuals" begin
        # A quarter of households transmit fast and their members stay infectious
        # for longer, the window read from the same id-indexed covariate as the
        # kernel. Simulating the model directly gives the reference means.
        n_households = 400
        fast = [h % 4 == 1 for h in 1:n_households for _ in 1:3]
        model = ModelSpec(
            HouseholdProcess(
                fill(3, n_households),
                (i, j) -> Exponential(fast[i] ? 1.0 : 10.0)
            );
            progression = [
                Transition(
                    :recovered; from = :infection,
                    delay = (rng, ind) -> fast[ind.id] ? 8.0 : 1.0, terminal = true
                ),
            ]
        )
        o = household_offspring(
            model; global_rate = λG, n_samples = 20_000,
            rng = StableRNG(26)
        )
        @test length(o.sizes) == 2

        rng = StableRNG(27)
        person_time = zeros(2)
        fast_household = [h % 4 == 1 for h in 1:n_households]
        for _ in 1:50
            by_household = person_time_by_household(simulate(model; rng), n_households)
            person_time .+= [
                sum(by_household[fast_household]),
                sum(by_household[.!fast_household]),
            ]
        end
        direct = λG .* person_time ./ (50 .* [n_households ÷ 4, 3n_households ÷ 4])
        @test o.households[1] == collect(1:4:n_households)
        @test o.means ≈ direct rtol = 0.03
    end

    @testset "a mean the recursion cannot give comes from the simulated households" begin
        # A random window's escape probabilities come from quadrature, whose
        # error the final-size recursion amplifies in a weakly transmitting
        # household of forty beyond what extended precision recovers.
        kernel, window = Exponential(50.0), Gamma(4, 0.25)
        @test_throws ErrorException household_final_size(40, kernel, window)
        sizes = [fill(3, 50); fill(40, 5)]
        model = ModelSpec(
            HouseholdProcess(sizes, kernel);
            progression = [
                Transition(
                    :recovered; from = :infection, delay = window,
                    terminal = true
                ),
            ]
        )
        o = household_offspring(
            model; global_rate = 0.5, n_samples = 20_000,
            rng = StableRNG(41)
        )
        rng = StableRNG(42)
        # Households 51 to 55 are the ones of forty.
        large = Float64[]
        for _ in 1:2_000
            by_household = person_time_by_household(simulate(model; rng), length(sizes))
            append!(large, by_household[51:55])
        end
        @test o.means[2] ≈ 0.5 * mean(large) rtol = 0.05
    end

    @testset "a bare process takes its own progression" begin
        # Without a terminal transition the infectious window never closes, so a
        # household would infect unboundedly many others.
        @test_throws ArgumentError household_offspring(
            HouseholdProcess(fill(3, 10), Exponential(1 / β)); global_rate = λG,
            n_samples = 10, rng = StableRNG(1)
        )
    end

    @testset "show" begin
        o = household_offspring(_markov(3); global_rate = λG)
        @test occursin("R*", sprint(show, o))
    end
end

@testset "published values" begin
    @testset "Ball, Mollison and Scalia-Tomba (1997), Figure 2" begin
        # Households of five, an exponential infectious period of mean 1 and a
        # per-pair local infection rate λ_L. The paper prints the mean number
        # infected besides the index case, and the global rate at which R*
        # reaches 1 (Ann. Appl. Probab. 7(1): 46-89, Figure 2 and eq. 3.14).
        for (λ_local, infected_besides_index, critical_rate) in [
                (0.125, 0.578283, 0.6336), (0.1875, 0.879315, 0.5321),
                (0.5, 2.033827, 0.3296), (1.25, 3.117259, 0.2429),
            ]
            d = household_final_size(5, Exponential(1 / λ_local), Exponential(1.0))
            @test mean(d) ≈ 1 + infected_besides_index atol = 1.0e-6

            model = ModelSpec(
                HouseholdProcess(fill(5, 10), Exponential(1 / λ_local));
                progression = [
                    Transition(
                        :recovered; from = :infection, rate = 1.0,
                        terminal = true
                    ),
                ]
            )
            o = household_offspring(model; global_rate = critical_rate)
            @test reproduction_number(o) ≈ 1.0 atol = 2.0e-4
        end
    end

    @testset "Ball, Mollison and Scalia-Tomba (1997), Tecumseh influenza" begin
        # Their Section 5 fit to the Tecumseh A(H3N2) household data: 567
        # households of one to five, a per-pair local rate of 0.0423, a fixed
        # infectious period of 4.1 days and a global rate of 0.1950. They report
        # a size-biased mean household outbreak of 1.4145 and R* of 1.1309.
        counts = [133, 189, 108, 106, 31]
        sizes = vcat([fill(n, counts[n]) for n in 1:5]...)
        model = ModelSpec(
            HouseholdProcess(sizes, Exponential(1 / 0.0423));
            progression = [
                Transition(
                    :recovered; from = :infection, delay = 4.1,
                    terminal = true
                ),
            ]
        )
        o = household_offspring(
            model; global_rate = 0.195, n_samples = 200,
            rng = StableRNG(1)
        )
        @test sum(o.mixing .* o.means) / (0.195 * 4.1) ≈ 1.4145 atol = 1.0e-4
        @test reproduction_number(o) ≈ 1.1309 atol = 1.0e-4
    end

    @testset "House and Keeling (2008) mean household outbreak" begin
        # Their closed forms for the mean number infected in a household of two
        # and of three, for a per-pair rate τ against a removal rate γ.
        τ, γ = 4.0, 1.0
        kernel, window = Exponential(1 / τ), Exponential(1 / γ)
        @test mean(household_final_size(2, kernel, window)) ≈ (2τ + γ) / (τ + γ)
        @test mean(household_final_size(3, kernel, window)) ≈
            (6τ^3 + 13τ^2 * γ + 6τ * γ^2 + γ^3) / ((τ + γ)^2 * (2τ + γ))
    end
end
