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
        r = decision_gradient(build, [e], _infected; n_runs = 4000, seed, n_initial = 1)
        exact = -λ * d * exp(-λ * d * (1 - e))
        @test abs(r.gradient[1] - exact) < 4 * r.stderr[1]
        @test abs(r.value - (1 + 1 - exp(-λ * d * (1 - e)))) < 4 * std(r.outcomes) / sqrt(length(r.outcomes))
    end

    @testset "leaky vaccine efficacy on a homogeneous population" begin
        build(θ) = ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = 30);
            progression = _recovery(2.0), interventions = [_LeakyDose(θ[1])]
        )
        θ = [0.4]
        r = decision_gradient(build, θ, _infected; n_runs = 4000, seed, n_initial = 2)
        fd = _fd_mean(build, θ, _infected, 1, 0.05; n_runs = 6000, seed = 500, n_initial = 2)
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
            r = decision_gradient(build, θ, _infected; n_runs = 6000, seed, n_initial = 1)
            s = score_function_gradient(build, θ, _infected; n_runs = 3000, seed, n_initial = 1)
            fd = _fd_mean(build, θ, _infected, 1, 0.05; n_runs = 10000, seed = 500, n_initial = 1)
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
        r = decision_gradient(build, θ, _infected; n_runs = 6000, seed, n_initial = 1)
        fd = _fd_mean(build, θ, _infected, 1, 0.05; n_runs = 10000, seed = 500, n_initial = 1)
        @test r.gradient[1] < 0
        @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.05 * abs(fd)
    end

    @testset "a replay keeps the other decisions on their draws" begin
        # With every decision keyed by person or pair, blocking one more contact
        # leaves the rest of the outbreak unchanged. The estimate from each run
        # then has a much smaller spread than with the two independent outbreaks
        # of the shared sequence (a spread near 1800 for this model).
        n = 160
        ring = [sort(unique([mod1(i + d, n) for d in (-2, -1, 1, 2, 7)])) for i in 1:n]
        build(θ) = ModelSpec(
            NetworkProcess(ring, Exponential(3.0)); progression = _recovery(4.0),
            interventions = [MassVaccination(leaky_efficacy = θ[1], eligibility_time = 0.0)]
        )
        n_runs = 400
        r = decision_gradient(
            build, [0.75], _infected; n_runs, seed, n_initial = 1, max_cases = n
        )
        @test r.stderr[1] * sqrt(n_runs) < 1200
    end

    @testset "a contact kernel parameter, through whether the contact falls in the window" begin
        # Contacts of a pair form a Poisson process of rate λ over the infectious
        # period d, so the susceptible is infected with probability
        # q = 1 - exp(-λ d), and dq/dλ = d exp(-λ d).
        d = 2.0
        build(θ) = ModelSpec(
            NetworkProcess([[2], [1]], Exponential(1 / θ[1])); progression = _recovery(d)
        )
        λ = 1.0
        r = decision_gradient(build, [λ], _infected; n_runs = 4000, seed, n_initial = 1)
        @test abs(r.gradient[1] - d * exp(-λ * d)) < 4 * r.stderr[1]

        # On a path no person is proposed to twice, and the final size is
        # 1 + sum_k q^k over the persons at distance k from the seed, averaged
        # over the seed.
        n = 5
        path = [filter(j -> 1 <= j <= n, [i - 1, i + 1]) for i in 1:n]
        pathbuild(θ) = ModelSpec(
            NetworkProcess(path, Exponential(1 / θ[1])); progression = _recovery(1.5)
        )
        λ = 0.8
        q = 1 - exp(-λ * 1.5)
        dq = 1.5 * exp(-λ * 1.5)
        exact = mean(
            sum(k * q^(k - 1) * dq * count(j -> abs(j - i) == k, 1:n) for k in 1:(n - 1))
                for i in 1:n
        )
        r = decision_gradient(pathbuild, [λ], _infected; n_runs = 6000, seed, n_initial = 1)
        @test abs(r.gradient[1] - exact) < 4 * r.stderr[1]
    end

    @testset "a kernel parameter and a probability together" begin
        build(θ) = ModelSpec(
            NetworkProcess([[2], [1]], Exponential(1 / θ[1])); progression = _recovery(2.0),
            interventions = [_LeakyDose(0.3)]
        )
        @test_throws ArgumentError decision_gradient(
            build, [3.0], _infected; n_runs = 20, seed, n_initial = 1
        )
    end

    @testset "a kernel parameter is refused where the comparisons it needs have no draw" begin
        # A risk that starts at a time inside the window is compared with the contact time.
        isolating(θ) = ModelSpec(
            NetworkProcess([[2], [1]], Exponential(1 / θ[1])); progression = _recovery(5.0),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [Isolation(delay = 1.0, duration = 3.0)]
        )
        @test_throws ArgumentError decision_gradient(
            isolating, [3.0], _infected; n_runs = 20, seed, n_initial = 1
        )
        # The order in which traces are handled changes the run.
        tracing(θ) = ModelSpec(
            NetworkProcess([[2], [1]], Exponential(1 / θ[1])); progression = _recovery(5.0),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [
                ContactTracing(OnSymptomOnset(), 0.5, Dirac(0.0), Quarantine(duration = 20.0)),
            ]
        )
        @test_throws ArgumentError decision_gradient(
            tracing, [3.0], _infected; n_runs = 20, seed, n_initial = 1
        )
        # A vaccine or schedule tied to calendar time compares the contact time.
        path = [[2], [1, 3], [2, 4], [3, 5], [4]]
        gated(iv) = θ -> ModelSpec(
            NetworkProcess(path, Exponential(1 / θ[1])); progression = _recovery(5.0),
            interventions = [iv]
        )
        for iv in (
                MassVaccination(eligibility_time = 2.0, leaky_efficacy = 1.0),
                MassVaccination(
                    eligibility_time = 0.0, leaky_efficacy = 1.0, delay_to_immunity = 1.0
                ),
                Scheduled(
                    MassVaccination(eligibility_time = 0.0, leaky_efficacy = 1.0);
                    start_time = 2.0
                ),
            )
            @test_throws ArgumentError decision_gradient(
                gated(iv), [3.0], _infected; n_runs = 20, seed, n_initial = 1
            )
        end
        # A vaccine in force from time zero compares nothing with the time.
        @test isfinite(
            decision_gradient(
                gated(MassVaccination(eligibility_time = 0.0, leaky_efficacy = 1.0)),
                [3.0], _infected; n_runs = 20, seed, n_initial = 1
            ).gradient[1]
        )
        # A contact is compared with a time horizon.
        horizon(θ) = ModelSpec(
            NetworkProcess([[2], [1]], Exponential(1 / θ[1])); progression = _recovery(5.0)
        )
        @test_throws ArgumentError decision_gradient(
            horizon, [3.0], _infected; n_runs = 20, seed, n_initial = 1, max_time = 10.0
        )
    end

    @testset "two proposals for one person, against the exact race probability" begin
        # People 1 and 2 are both infected at time zero and each may infect
        # person 3, with contact rates θ and 1 and an infectious period d.
        # Person 1 infects person 3 when its contact comes first and inside
        # the period, with probability θ/(θ + 1) (1 - exp(-(θ + 1) d)). Two of
        # the three people are seeded, so the pair is seeded with probability 1/3.
        by_first(state) = (
            p = individuals(state)[3];
            isfinite(p.infection_time) && p.parent_id == 1 ? 1.0 : 0.0
        )
        function exact(θ, d)
            e = exp(-(θ + 1) * d)
            return (
                (1 - e) / (θ + 1)^2 + θ / (θ + 1) * d * e
            ) / 3
        end
        exact_inf(θ) = 1 / (3 * (θ + 1)^2)
        for (d, θ) in ((Inf, 1.0), (Inf, 3.0), (1.5, 1.0), (1.5, 2.0))
            build(ϑ) = ModelSpec(
                NetworkProcess(
                    [[3], [3], [1, 2]], (i, j) -> Exponential(i == 1 ? 1 / ϑ[1] : 1.0)
                );
                progression = _recovery(d)
            )
            r = decision_gradient(build, [θ], by_first; n_runs = 4000, seed, n_initial = 2)
            @test abs(r.gradient[1] - (isinf(d) ? exact_inf(θ) : exact(θ, d))) < 4 * r.stderr[1]
        end
    end

    @testset "a kernel parameter on a network with cycles, against a finite difference" begin
        ring = [sort(unique([mod1(i + d, 40) for d in (-2, -1, 1, 2, 7)])) for i in 1:40]
        build(θ) = ModelSpec(
            NetworkProcess(ring, Exponential(1 / θ[1])); progression = _recovery(6.0)
        )
        θ = [0.12]
        fd = _fd_mean(build, θ, _infected, 1, 0.02; n_runs = 10000, seed = 500, n_initial = 1)
        r = decision_gradient(build, θ, _infected; n_runs = 3000, seed, n_initial = 1)
        @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.1 * abs(fd)
        # With a cap on cases, which the score-function estimator does not take.
        contained(state) = containment_probability([state]; max_cases = 12).proportion
        θ = [0.12]
        fd = _fd_mean(
            build, θ, contained, 1, 0.01; n_runs = 20000, seed = 500,
            n_initial = 1, max_cases = 160
        )
        r = decision_gradient(
            build, θ, contained; n_runs = 3000, seed, n_initial = 1, max_cases = 160
        )
        @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.1 * abs(fd)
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
        isolated = [
            Isolation(delay = Exponential(4.0), duration = Inf),
        ]
        fixed_places = (
            θ -> ModelSpec(
                NetworkProcess(adj, Exponential(1.0)); progression = _recovery(θ[1])
            ),
            θ -> ModelSpec(
                NetworkProcess(adj, Exponential(1.0)); progression = _recovery(Dirac(θ[1]))
            ),
            θ -> ModelSpec(
                NetworkProcess(adj, Exponential(1.0)); progression = _recovery(6.0),
                attributes = clinical_presentation(incubation_period = Dirac(θ[1])),
                interventions = [Isolation(delay = 0.0, duration = Inf)]
            ),
            θ -> ModelSpec(
                NetworkProcess(adj, Exponential(1.0)); progression = _recovery(6.0),
                attributes = clinical_presentation(incubation_period = Dirac(0.0)),
                interventions = [
                    isolated...,
                    ContactTracing(OnSymptomOnset(), 0.8, θ[1], Quarantine(duration = 20.0)),
                ]
            ),
            θ -> ModelSpec(
                NetworkProcess(adj, Exponential(1.0)); progression = _recovery(6.0),
                attributes = clinical_presentation(incubation_period = Dirac(0.0)),
                interventions = [
                    isolated...,
                    ContactTracing(
                        OnSymptomOnset(), 0.8, Dirac(0.0), Quarantine(duration = θ[1])
                    ),
                ]
            ),
        )
        for build in fixed_places
            @test_throws ArgumentError decision_gradient(
                build, [2.0], _infected; n_runs = 20, seed, n_initial = 1, max_cases = 12
            )
        end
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
                build, θ, (contained, _infected), 1, 0.2; n_runs = 10000, seed = 500,
                n_initial = 1, max_cases = cap
            )
            for (outcome, fd) in zip((contained, _infected), fds)
                r = decision_gradient(
                    build, θ, outcome; n_runs = 4000, seed, n_initial = 1, max_cases = cap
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
            r = decision_gradient(build, [θ], _infected; n_runs = 10000, seed, n_initial = 1)
            @test abs(r.gradient[1] - g / (θ + g)^2) < 4 * r.stderr[1]
            @test abs(r.value - (1 + θ / (θ + g))) < 4 * std(r.outcomes) / sqrt(length(r.outcomes))
        end
    end

    @testset "an isolation delay is differentiated through the contacts it precedes" begin
        # A finite duration longer than the infectious period gives the same
        # model, and a delay in it is differentiated by the score of its draw.
        ring(n) = [
            sort(unique([mod1(i + d, n) for d in (-2, -1, 1, 2, 7)])) for i in 1:n
        ]
        isolation(n, duration) = θ -> ModelSpec(
            NetworkProcess(ring(n), Exponential(1.0)); progression = _recovery(6.0),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [Isolation(; delay = Exponential(θ[1]), duration)]
        )
        n_runs = 1000
        for n in (40, 160, 640)
            fd = _fd_mean(
                isolation(n, Inf), [2.0], _infected, 1, 0.2; n_runs = 5000, seed = 500,
                n_initial = 1, max_cases = 160
            )
            r = decision_gradient(
                isolation(n, Inf), [2.0], _infected; n_runs, seed, n_initial = 1, max_cases = 160
            )
            score = decision_gradient(
                isolation(n, 1000.0), [2.0], _infected; n_runs, seed, n_initial = 1, max_cases = 160
            )
            @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.1 * abs(fd)
            @test r.stderr[1] < score.stderr[1] / 2
        end
    end

    @testset "a kernel parameter under an isolation that ends the window, against a finite difference" begin
        # The isolation closes the infectious window, so no contact is compared
        # with it. A release inside the window is a threshold the estimate would
        # miss and is refused.
        ring = [sort(unique([mod1(i + d, 40) for d in (-2, -1, 1, 2, 7)])) for i in 1:40]
        contained(state) = containment_probability([state]; max_cases = 12).proportion
        model(θ, delay, duration) = ModelSpec(
            NetworkProcess(ring, Exponential(1 / θ[1])); progression = _recovery(6.0),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [Isolation(; delay, duration = duration)]
        )
        for delay in (Exponential(2.0), 1.5)
            build(θ) = model(θ, delay, Inf)
            fd = _fd_mean(
                build, [0.4], contained, 1, 0.05; n_runs = 20000, seed = 500,
                n_initial = 1, max_cases = 160
            )
            r = decision_gradient(
                build, [0.4], contained; n_runs = 2000, seed, n_initial = 1, max_cases = 160
            )
            @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.1 * abs(fd)
        end
        @test_throws r"risk that starts or ends at a time" decision_gradient(
            θ -> model(θ, Exponential(2.0), 1000.0), [1.0], _infected;
            n_runs = 10, seed, n_initial = 1, max_cases = 160
        )
    end

    @testset "two isolations are not differentiated pathwise" begin
        # The pathwise path tracks one isolation per case. With two, the score estimate is used.
        ring(n) = [
            sort(unique([mod1(i + d, n) for d in (-2, -1, 1, 2, 7)])) for i in 1:n
        ]
        build(θ) = ModelSpec(
            NetworkProcess(ring(40), Exponential(1.0)); progression = _recovery(6.0),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [
                Isolation(; delay = Exponential(θ[1]), duration = Inf),
                Isolation(; delay = Exponential(θ[1]), duration = Inf),
            ]
        )
        fd = _fd_mean(
            build, [2.0], _infected, 1, 0.2; n_runs = 5000, seed = 500,
            n_initial = 1, max_cases = 160
        )
        r = decision_gradient(
            build, [2.0], _infected; n_runs = 2000, seed, n_initial = 1, max_cases = 160
        )
        @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.1 * abs(fd)
    end

    @testset "an outcome that reads the isolation sees it recorded" begin
        ring(n) = [
            sort(unique([mod1(i + d, n) for d in (-2, -1, 1, 2, 7)])) for i in 1:n
        ]
        build(θ) = ModelSpec(
            NetworkProcess(ring(40), Exponential(1.0)); progression = _recovery(6.0),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [Isolation(; delay = Exponential(θ[1]), duration = Inf)]
        )
        isolated(st) = count(is_isolated, individuals(st))
        r = decision_gradient(
            build, [2.0], isolated; n_runs = 400, seed, n_initial = 1, max_cases = 160
        )
        @test r.value > 1
    end

    @testset "a pair with a known answer for the earliest of two proposals" begin
        # Two seeds each propose a contact with the one susceptible, and the
        # earlier proposal is kept. The susceptible is infected unless both
        # contacts fall after their infectious periods. The probability is
        # 1 - (g / (θ + g))^2 and the derivative in θ is 2 g^2 / (θ + g)^3.
        g, θ = 2.0, 3.0
        build(θ) = ModelSpec(
            NetworkProcess([[3], [3], [1, 2]], Exponential(g));
            progression = _recovery(Exponential(θ[1]))
        )
        r = decision_gradient(
            build, [θ], _infected; n_runs = 10000, seed, initial_cases = [1, 2]
        )
        @test abs(r.gradient[1] - 2 * g^2 / (θ + g)^3) < 4 * r.stderr[1]
        @test abs(r.value - (3 - (g / (θ + g))^2)) < 4 * std(r.outcomes) / sqrt(length(r.outcomes))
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
            interventions = [Isolation(delay = _StrippedLaw(θ[1]), duration = 1000.0)]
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
        rate(θ) = ModelSpec(
            HomogeneousProcess(; transmission_rate = θ[1], population_size = 30);
            progression = _recovery(5.0)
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
        r = decision_gradient(build, θ, _infected; n_runs = 6000, seed)
        for (j, h) in ((1, 0.05), (2, 0.05))
            fd = _fd_mean(build, θ, _infected, j, h; n_runs = 8000, seed = 500)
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
        r = decision_gradient(build, θ, _infected; n_runs = 6000, seed, n_initial = 1)
        fd = _fd_mean(build, θ, _infected, 1, 0.05; n_runs = 15000, seed = 500, n_initial = 1)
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
                build, θ, (contained, _infected), 1, 0.05; n_runs = 10000, seed = 500,
                n_initial = 1, max_cases = cap
            )
            for (outcome, fd) in zip((contained, _infected), fds)
                r = decision_gradient(
                    build, θ, outcome; n_runs = 3000, seed, n_initial = 1, max_cases = cap
                )
                @test (outcome === contained ? 1 : -1) * r.gradient[1] > 0
                @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.05 * abs(fd)
            end
        end
    end

    @testset "the standard error grows with outbreak size, against a finite difference" begin
        ring(n) = [
            sort(unique([mod1(i - 2, n), mod1(i - 1, n), mod1(i + 1, n), mod1(i + 2, n), mod1(i + 7, n)]))
                for i in 1:n
        ]
        vaccinated(n) = θ -> ModelSpec(
            NetworkProcess(ring(n), Exponential(3.0)); progression = _recovery(4.0),
            interventions = [MassVaccination(leaky_efficacy = θ[1], eligibility_time = 0.0)]
        )
        traced(n) = θ -> ModelSpec(
            NetworkProcess(ring(n), Exponential(1.0)); progression = _recovery(6.0),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [
                Isolation(delay = Exponential(4.0), duration = Inf),
                ContactTracing(OnSymptomOnset(), θ[1], Dirac(0.0), Quarantine(duration = 20.0)),
            ]
        )
        isolated(n) = θ -> ModelSpec(
            NetworkProcess(ring(n), Exponential(1.0)); progression = _recovery(6.0),
            attributes = clinical_presentation(incubation_period = Dirac(0.0)),
            interventions = [Isolation(delay = Exponential(θ[1]), duration = Inf)]
        )
        n_runs = 1500
        for (make, θ, h, with_containment) in (
                (vaccinated, [0.75], 0.05, true), (traced, [0.5], 0.05, false),
                (isolated, [2.0], 0.2, false),
            )
            spread = Float64[]
            for n in (40, 160)
                cap = n ÷ 4
                contained(state) = containment_probability([state]; max_cases = cap).proportion
                outcomes = with_containment ? (contained, _infected) : (_infected,)
                fds = _fd_mean(
                    make(n), θ, outcomes, 1, h; n_runs = 3000, seed = 500,
                    n_initial = 1, max_cases = cap
                )
                for (outcome, fd) in zip(outcomes, fds)
                    r = decision_gradient(
                        make(n), θ, outcome; n_runs, seed, n_initial = 1, max_cases = cap
                    )
                    @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.05 * abs(fd)
                    outcome === _infected && push!(spread, r.stderr[1] * sqrt(n_runs))
                end
            end
            @test spread[2] > 1.5 * spread[1]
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

    @testset "a kernel parameter in a household process is refused" begin
        build(θ) = ModelSpec(
            HouseholdProcess(fill(3, 2), Exponential(1 / θ[1]));
            progression = _recovery(2.0)
        )
        @test_throws ArgumentError decision_gradient(
            build, [1.0], _infected; n_runs = 4, seed, n_initial = 1
        )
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
