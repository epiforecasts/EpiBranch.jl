using Distributions
using Random
using Statistics
using StochasticAD

# A leaky vaccine with efficacy as a parameter: every exposure from time zero
# is blocked with probability `efficacy`.
struct _LeakyDose{E} <: EpiBranch.AbstractIntervention
    efficacy::E
end
function EpiBranch.competing_risk(v::_LeakyDose, parent, contact, state)
    return Risk(event_time = 0.0, block_probability = v.efficacy)
end

# A risk whose start is the parameter, so the parameter reaches a time.
struct _TimedRisk{T} <: EpiBranch.AbstractIntervention
    start::T
end
function EpiBranch.competing_risk(v::_TimedRisk, parent, contact, state)
    return Risk(event_time = v.start, block_probability = 0.5)
end

_recovery(ip) = [Transition(:recovered; from = :infection, delay = ip, terminal = true)]
_infected(state) = count(ind -> isfinite(ind.infection_time), individuals(state))

# Central finite difference of the mean outcome. Both ends use the same seeds,
# giving the runs common random numbers.
# A tuple of outcomes gives one finite difference per outcome from the same runs.
function _fd_mean(build, θ, outcome, j, h; n_runs, seed, kwargs...)
    outcomes = outcome isa Tuple ? outcome : (outcome,)
    function mean_at(t)
        sums = zeros(length(outcomes))
        for i in 1:n_runs
            state = simulate(build(t); rng = Random.Xoshiro(seed + i), kwargs...)
            sums .+= [o(state) for o in outcomes]
        end
        return sums ./ n_runs
    end
    up = copy(θ)
    down = copy(θ)
    up[j] += h
    down[j] -= h
    d = (mean_at(up) - mean_at(down)) / 2h
    return outcome isa Tuple ? d : only(d)
end

@testset "decision_gradient" begin
    seed = 10

    @testset "a pair with a known answer" begin
        # One seed and one susceptible. Contacts form a Poisson process of
        # rate λ over the infectious period d, and each is blocked with
        # probability e, so the susceptible is infected with probability
        # 1 - exp(-λ d (1 - e)) and the derivative of the mean number
        # infected with respect to e is -λ d exp(-λ d (1 - e)).
        λ, d, e = 1.0, 2.0, 0.3
        build(θ) = ModelSpec(
            NetworkProcess([[2], [1]], Exponential(1 / λ));
            progression = _recovery(d), interventions = [_LeakyDose(θ[1])]
        )
        r = decision_gradient(build, [e], _infected; n_runs = 8000, seed, n_initial = 1)
        exact = -λ * d * exp(-λ * d * (1 - e))
        @test abs(r.gradient[1] - exact) < 4 * r.stderr[1]
        @test r.value ≈ 1 + 1 - exp(-λ * d * (1 - e)) atol = 0.03
    end

    @testset "leaky vaccine efficacy on a homogeneous population" begin
        build(θ) = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = 30);
            progression = _recovery(2.0), interventions = [_LeakyDose(θ[1])]
        )
        θ = [0.4]
        r = decision_gradient(build, θ, _infected; n_runs = 8000, seed, n_initial = 2)
        fd = _fd_mean(build, θ, _infected, 1, 0.05; n_runs = 12000, seed = 500, n_initial = 2)
        @test r.gradient[1] < 0
        @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.05 * abs(fd)
    end

    @testset "vaccine efficacy on a network, against the score-function estimator" begin
        adj = [[2, 3], [1, 3, 4], [1, 2, 5], [2, 5, 6], [3, 4, 7], [4, 7], [5, 6, 8], [7]]
        for kw in (θ -> (leaky_efficacy = θ[1],), θ -> (all_or_nothing_efficacy = θ[1], leaky_efficacy = 1.0))
            build(θ) = ModelSpec(
                NetworkProcess(adj, Exponential(2.0)); progression = _recovery(4.0),
                interventions = [
                    MassVaccination(; kw(θ)..., eligibility_time = 0.0),
                ]
            )
            θ = [0.4]
            r = decision_gradient(build, θ, _infected; n_runs = 12000, seed, n_initial = 1)
            s = score_function_gradient(build, θ, _infected; n_runs = 6000, seed, n_initial = 1)
            fd = _fd_mean(build, θ, _infected, 1, 0.05; n_runs = 20000, seed = 500, n_initial = 1)
            @test r.gradient[1] < 0
            @test abs(r.gradient[1] - s.gradient[1]) < 4 * hypot(r.stderr[1], s.stderr[1]) + 0.05 * abs(fd)
            @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.05 * abs(fd)
        end
    end

    @testset "vaccination coverage is a probability the race draws against" begin
        adj = [[2, 3], [1, 3, 4], [1, 2, 5], [2, 5, 6], [3, 4, 7], [4, 7], [5, 6, 8], [7]]
        build(θ) = ModelSpec(
            NetworkProcess(adj, Exponential(2.0)); progression = _recovery(4.0),
            interventions = [
                MassVaccination(leaky_efficacy = 0.9, coverage = θ[1], eligibility_time = 0.0),
            ]
        )
        θ = [0.5]
        r = decision_gradient(build, θ, _infected; n_runs = 12000, seed, n_initial = 1)
        fd = _fd_mean(build, θ, _infected, 1, 0.05; n_runs = 20000, seed = 500, n_initial = 1)
        @test r.gradient[1] < 0
        @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.05 * abs(fd)
    end

    @testset "a parameter that is a fixed time is refused" begin
        adj = [[2, 3], [1, 3, 4], [1, 2, 5], [2, 5, 6], [3, 4, 7], [4, 7], [5, 6, 8], [7]]
        late_dose(θ) = ModelSpec(
            NetworkProcess(adj, Exponential(1.0)); progression = _recovery(6.0),
            interventions = [_TimedRisk(θ[1])]
        )
        @test_throws ArgumentError decision_gradient(
            late_dose, [1.0], _infected; n_runs = 5, seed, n_initial = 1
        )
        fixed_delay(θ) = ModelSpec(
            NetworkProcess(adj, Exponential(1.0)); progression = _recovery(6.0),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [Isolation(delay = θ[1], duration = Inf)]
        )
        @test_throws ArgumentError decision_gradient(
            fixed_delay, [2.0], _infected; n_runs = 5, seed, n_initial = 1
        )
    end

    @testset "a parameter in the law of a delay, with the outcome against a finite difference" begin
        cap = 12
        contained(state) = containment_probability([state]; max_cases = cap).proportion
        ring = [
            sort(unique([mod1(i - 2, 40), mod1(i - 1, 40), mod1(i + 1, 40), mod1(i + 2, 40), mod1(i + 7, 40)]))
                for i in 1:40
        ]
        isolation_delay(θ) = ModelSpec(
            NetworkProcess(ring, Exponential(1.0)); progression = _recovery(6.0),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [Isolation(delay = Exponential(θ[1]), duration = Inf)]
        )
        incubation(θ) = ModelSpec(
            NetworkProcess(ring, Exponential(1.0)); progression = _recovery(6.0),
            attributes = clinical_presentation(incubation_period = Exponential(θ[1])),
            interventions = [Isolation(delay = 0.0, duration = Inf)]
        )
        tracing_delay(θ) = ModelSpec(
            NetworkProcess(ring, Exponential(1.0)); progression = _recovery(6.0),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [
                Isolation(delay = Exponential(4.0), duration = Inf),
                ContactTracing(
                    OnSymptomOnset(), 0.8, Exponential(θ[1]), Quarantine(duration = 20.0)
                ),
            ]
        )
        for (build, θ) in ((isolation_delay, [2.0]), (incubation, [2.0]), (tracing_delay, [2.0]))
            fds = _fd_mean(
                build, θ, (contained, _infected), 1, 0.2; n_runs = 20000, seed = 500,
                n_initial = 1, max_cases = cap
            )
            for (outcome, fd) in zip((contained, _infected), fds)
                r = decision_gradient(
                    build, θ, outcome; n_runs = 8000, seed, n_initial = 1, max_cases = cap
                )
                @test (outcome === contained ? -1 : 1) * r.gradient[1] > 0
                @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.05 * abs(fd)
            end
        end
    end

    @testset "a pair with a known answer for a delay law, against the window and a timed risk" begin
        # Infection probability θ / (θ + g), derivative g / (θ + g)^2 in θ.
        g, θ = 2.0, 3.0
        window(θ) = ModelSpec(
            NetworkProcess([[2], [1]], Exponential(g));
            progression = _recovery(Exponential(θ[1]))
        )
        isolation(θ) = ModelSpec(
            NetworkProcess([[2], [1]], Exponential(g)); progression = _recovery(1.0e6),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [Isolation(delay = Exponential(θ[1]), duration = Inf)]
        )
        for build in (window, isolation)
            r = decision_gradient(build, [θ], _infected; n_runs = 20000, seed, n_initial = 1)
            @test abs(r.gradient[1] - g / (θ + g)^2) < 4 * r.stderr[1]
            @test r.value ≈ 1 + θ / (θ + g) atol = 0.03
        end
    end

    @testset "a pair with a known answer for the earliest of two proposals" begin
        # Two seeds each propose a contact with the one susceptible, and the
        # earlier proposal is kept. The susceptible is infected unless both
        # contacts fall after their infectious periods, so the probability is
        # 1 - (g / (θ + g))^2 and the derivative in θ is 2 g^2 / (θ + g)^3.
        g, θ = 2.0, 3.0
        build(θ) = ModelSpec(
            NetworkProcess([[3], [3], [1, 2]], Exponential(g));
            progression = _recovery(Exponential(θ[1]))
        )
        r = decision_gradient(
            build, [θ], _infected; n_runs = 20000, seed, initial_cases = [1, 2]
        )
        @test abs(r.gradient[1] - 2 * g^2 / (θ + g)^3) < 4 * r.stderr[1]
        @test r.value ≈ 3 - (g / (θ + g))^2 atol = 0.03
    end

    @testset "a parameter in a delay law whose draw drops the derivative is refused" begin
        # The draw is a plain float, which has no derivative to track.
        struct _StrippedLaw{T} <: ContinuousUnivariateDistribution
            θ::T
        end
        Distributions.params(d::_StrippedLaw) = (d.θ,)
        Base.rand(rng::AbstractRNG, d::_StrippedLaw) = 1.0 + 0.0 * rand(rng)
        Distributions.logpdf(::_StrippedLaw, x::Real) = 0.0
        adj = [[2], [1, 3], [2]]
        shape(θ) = ModelSpec(
            NetworkProcess(adj, Exponential(1.0)); progression = _recovery(5.0),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [Isolation(delay = _StrippedLaw(θ[1]), duration = Inf)]
        )
        err = try
            decision_gradient(shape, [2.0], _infected; n_runs = 5, seed, n_initial = 1, max_cases = 12)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("_StrippedLaw", err.msg)
    end

    @testset "a parameter in a transmission rate is refused" begin
        adj = [[2], [1, 3], [2]]
        rate(θ) = ModelSpec(
            NetworkProcess(adj, Exponential(1 / θ[1])); progression = _recovery(5.0)
        )
        err = try
            decision_gradient(rate, [0.1], _infected; n_runs = 5, seed, n_initial = 1)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("transmission rate", err.msg)
    end

    @testset "a rate or kernel parameter on a routed network is refused" begin
        adj = [[2], [1, 3], [2]]
        kernel_rate(θ) = ModelSpec(
            RoutedNetwork(
                [
                    RouteWindow(
                        :c; until = (:recovered,), kernel = Exponential(1 / θ[1]), reach = adj
                    ),
                ]
            );
            progression = _recovery(5.0)
        )
        external(θ) = ModelSpec(
            RoutedNetwork(
                [RouteWindow(:c; until = (:recovered,), kernel = Exponential(2.0), reach = adj)];
                introductions = IntroductionHazard(rate = θ[1])
            ); progression = _recovery(5.0)
        )
        for build in (kernel_rate, external)
            @test_throws ArgumentError decision_gradient(
                build, [0.1], _infected; n_runs = 5, seed, n_initial = 1
            )
        end
    end

    @testset "a model on the count-level path is refused" begin
        build(θ) = ModelSpec(
            BranchingProcess(
                Poisson(2.5), DiscreteNonParametric(1:3, [0.3, 0.5, 0.2]);
                population = Population(1000)
            );
            interventions = [
                CapacityConstrained(
                    GroupVaccination(leaky_efficacy = θ[1], group_key = :type);
                    budget_per_period = 10.0, period = 1.0
                ),
            ]
        )
        @test EpiBranch.count_rule(build([0.4])) !== nothing
        kwargs = (; n_initial = 5, max_time = 5.0, max_cases = nothing, max_generations = nothing)
        @test_throws ArgumentError decision_gradient(
            build, [0.4], _infected; n_runs = 5, seed, kwargs...
        )
    end

    @testset "the global generator of StochasticAD is left as it was" begin
        build(θ) = ModelSpec(
            NetworkProcess([[2], [1]], Exponential(1.0));
            progression = _recovery(2.0), interventions = [_LeakyDose(θ[1])]
        )
        before = copy(StochasticAD.RNG)
        decision_gradient(build, [0.3], _infected; n_runs = 20, seed, n_initial = 1)
        @test StochasticAD.RNG == before
    end

    @testset "leaky protection in households, with two parameters" begin
        build(θ) = ModelSpec(
            HouseholdProcess(fill(4, 5), Exponential(2.0));
            progression = _recovery(4.0),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [
                _LeakyDose(θ[1]),
                Isolation(delay = 1.0, duration = Inf, post_isolation_transmission = θ[2]),
            ]
        )
        θ = [0.3, 0.5]
        r = decision_gradient(build, θ, _infected; n_runs = 12000, seed)
        for (j, h) in ((1, 0.05), (2, 0.05))
            fd = _fd_mean(build, θ, _infected, j, h; n_runs = 16000, seed = 500)
            @test abs(r.gradient[j] - fd) < 4 * r.stderr[j] + 0.05 * abs(fd)
        end
    end

    @testset "tracing coverage on a network" begin
        adj = [[2, 3], [1, 3, 4], [1, 2, 5], [2, 5, 6], [3, 4, 7], [4, 7], [5, 6, 8], [7]]
        build(θ) = ModelSpec(
            NetworkProcess(adj, Exponential(1.0)); progression = _recovery(6.0),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [
                Isolation(delay = Exponential(2.0), duration = Inf),
                ContactTracing(OnSymptomOnset(), θ[1], Dirac(0.0), Quarantine(duration = 20.0)),
            ]
        )
        θ = [0.5]
        r = decision_gradient(build, θ, _infected; n_runs = 12000, seed, n_initial = 1)
        fd = _fd_mean(build, θ, _infected, 1, 0.05; n_runs = 30000, seed = 500, n_initial = 1)
        @test r.gradient[1] < 0
        @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.05 * abs(fd)
    end

    @testset "containment probability and final size against tracing coverage and vaccine efficacy" begin
        cap = 12
        contained(state) = containment_probability([state]; max_cases = cap).proportion
        ring = [
            sort(unique([mod1(i - 2, 40), mod1(i - 1, 40), mod1(i + 1, 40), mod1(i + 2, 40), mod1(i + 7, 40)]))
                for i in 1:40
        ]
        vaccinated(θ) = ModelSpec(
            NetworkProcess(ring, Exponential(3.0)); progression = _recovery(4.0),
            interventions = [MassVaccination(leaky_efficacy = θ[1], eligibility_time = 0.0)]
        )
        traced(θ) = ModelSpec(
            NetworkProcess(ring, Exponential(1.0)); progression = _recovery(6.0),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [
                Isolation(delay = Exponential(4.0), duration = Inf),
                ContactTracing(OnSymptomOnset(), θ[1], Dirac(0.0), Quarantine(duration = 20.0)),
            ]
        )
        for (build, θ) in ((vaccinated, [0.75]), (traced, [0.5]))
            fds = _fd_mean(
                build, θ, (contained, _infected), 1, 0.05; n_runs = 20000, seed = 500,
                n_initial = 1, max_cases = cap
            )
            for (outcome, fd) in zip((contained, _infected), fds)
                r = decision_gradient(
                    build, θ, outcome; n_runs = 6000, seed, n_initial = 1, max_cases = cap
                )
                @test (outcome === contained ? 1 : -1) * r.gradient[1] > 0
                @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.05 * abs(fd)
            end
        end
    end

    @testset "a parameter that enters no probability has a zero gradient" begin
        build(θ) = ModelSpec(
            NetworkProcess([[2], [1]], Exponential(1.0));
            progression = _recovery(2.0), interventions = [_LeakyDose(0.3)]
        )
        r = decision_gradient(build, [1.0], _infected; n_runs = 50, seed, n_initial = 1)
        @test r.gradient == [0.0]
        @test r.stderr == [0.0]
    end

    @testset "inputs are checked" begin
        build(θ) = ModelSpec(
            NetworkProcess([[2], [1]], Exponential(1.0));
            progression = _recovery(2.0), interventions = [_LeakyDose(θ[1])]
        )
        @test_throws ArgumentError decision_gradient(build, [0.3], _infected; n_runs = 1)
        @test_throws ArgumentError decision_gradient(θ -> 1.0, [0.3], _infected; n_runs = 10)
        # The fallback that runs when StochasticAD is not loaded.
        @test_throws ArgumentError invoke(
            EpiBranch._decision_run, Tuple{Any, Any, Any, Any}, build, [0.3], _infected, 1
        )
    end
end
