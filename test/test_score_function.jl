using Distributions
using ForwardDiff
using Random
using Statistics

# Central finite difference of the mean outcome. Both ends use the same seeds,
# giving the runs common random numbers.
function _fd_mean_outcome(build, θ, outcome, j, h; n_runs, seed, kwargs...)
    function mean_at(t)
        return mean(
            outcome(simulate(build(t); rng = Random.Xoshiro(seed + i), kwargs...))
                for i in 1:n_runs
        )
    end
    up = copy(θ)
    down = copy(θ)
    up[j] += h
    down[j] -= h
    return (mean_at(up) - mean_at(down)) / 2h
end

# A per-contact risk the infection likelihood does not declare compatible.
struct _UndeclaredBlock <: EpiBranch.AbstractIntervention end
function EpiBranch.competing_risk(::_UndeclaredBlock, parent, contact, state)
    return Risk(block_probability = 1.0)
end

_final_size(state) = count(ind -> isfinite(ind.infection_time), individuals(state))

@testset "score_function_gradient" begin
    n_runs = 6000
    seed = 10

    @testset "final size on a small network" begin
        adj = [[2, 3], [1, 3, 4], [1, 2, 5], [2, 5, 6], [3, 4, 7], [4, 7], [5, 6, 8], [7]]
        build(θ) = ModelSpec(NetworkProcess(adj, Exponential(θ[1])); progression = _sir(4.0))
        θ = [3.0]
        r = score_function_gradient(build, θ, _final_size; n_runs, seed, n_initial = 1)
        fd = _fd_mean_outcome(build, θ, _final_size, 1, 0.3; n_runs, seed, n_initial = 1)
        @test r.gradient[1] < 0
        @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.05 * abs(fd)

        # The control variate lowers the variance of the plain estimator.
        raw = r.outcomes .* r.scores[:, 1]
        @test r.stderr[1] < std(raw) / sqrt(n_runs)
    end

    @testset "final size on households, with two parameters" begin
        sizes = fill(4, 6)
        function build(θ)
            return ModelSpec(
                HouseholdProcess(sizes, Weibull(θ[1], θ[2]));
                progression = _sir(4.0)
            )
        end
        θ = [1.5, 3.0]
        r = score_function_gradient(build, θ, _final_size; n_runs, seed)
        for (j, h) in ((1, 0.15), (2, 0.3))
            fd = _fd_mean_outcome(build, θ, _final_size, j, h; n_runs, seed)
            @test abs(r.gradient[j] - fd) < 4 * r.stderr[j] + 0.05 * abs(fd)
        end
    end

    @testset "final size on a homogeneous population" begin
        build(θ) = ModelSpec(
            HomogeneousProcess(; transmission_rate = θ[1], population_size = 12);
            progression = _sir(4.0)
        )
        θ = [0.6]
        r = score_function_gradient(build, θ, _final_size; n_runs, seed, n_initial = 1)
        fd = _fd_mean_outcome(build, θ, _final_size, 1, 0.05; n_runs, seed, n_initial = 1)
        @test r.gradient[1] > 0
        @test abs(r.gradient[1] - fd) < 4 * r.stderr[1] + 0.05 * abs(fd)
    end

    @testset "an intervention the likelihood cannot represent is refused" begin
        adj = [[2], [1, 3], [2]]
        build(θ) = ModelSpec(
            NetworkProcess(adj, Exponential(θ[1])); progression = _sir(4.0),
            interventions = [_UndeclaredBlock()]
        )
        @test_throws ArgumentError score_function_gradient(build, [3.0], _final_size; n_runs = 3)
    end

    @testset "a parameter that enters only an intervention delay is refused" begin
        adj = [[2, 3], [1, 3, 4], [1, 2, 5], [2, 5, 6], [3, 4, 7], [4, 7], [5, 6, 8], [7]]
        function build(θ)
            return ModelSpec(
                NetworkProcess(adj, Exponential(3.0)); progression = _sir(4.0),
                interventions = [Isolation(delay = Exponential(θ[1]), duration = Inf)]
            )
        end
        @test_throws r"parameter 1 enters an intervention" score_function_gradient(
            build, [1.0], _final_size; n_runs = 20, n_initial = 1
        )
    end

    @testset "a vaccine efficacy, which the likelihood reads, is not refused" begin
        adj = [[2, 3], [1, 3, 4], [1, 2, 5], [2, 5, 6], [3, 4, 7], [4, 7], [5, 6, 8], [7]]
        build(θ) = ModelSpec(
            NetworkProcess(adj, Exponential(2.0)); progression = _sir(4.0),
            interventions = [
                MassVaccination(
                    leaky_efficacy = θ[1], eligibility_time = 0.0
                ),
            ]
        )
        r = score_function_gradient(build, [0.4], _final_size; n_runs = 100, n_initial = 1)
        @test isfinite(r.gradient[1])
    end

    @testset "a parameter with a zero score in every run is refused" begin
        adj = [[2, 3], [1, 3, 4], [1, 2, 5], [2, 5, 6], [3, 4, 7], [4, 7], [5, 6, 8], [7]]
        # The model does not use θ[2]. It passes the intervention check, so
        # only the zero-score check can refuse it.
        function build(θ)
            return ModelSpec(NetworkProcess(adj, Exponential(θ[1])); progression = _sir(4.0))
        end
        @test_throws r"score of parameter 2 is zero" score_function_gradient(
            build, [3.0, 1.0], _final_size; n_runs = 20, n_initial = 1
        )
    end

    @testset "a parameter shared with an intervention delay is refused" begin
        adj = [[2, 3], [1, 3, 4], [1, 2, 5], [2, 5, 6], [3, 4, 7], [4, 7], [5, 6, 8], [7]]
        function build(θ)
            return ModelSpec(
                NetworkProcess(adj, Exponential(θ[1])); progression = _sir(4.0),
                interventions = [Isolation(delay = Exponential(θ[1]), duration = Inf)]
            )
        end
        @test_throws r"parameter 1 enters an intervention" score_function_gradient(
            build, [1.0], _final_size; n_runs = 20, n_initial = 1
        )
    end

    @testset "a parameter at the upper edge of its domain is nudged downwards" begin
        adj = [[2, 3], [1, 3, 4], [1, 2, 5], [2, 5, 6], [3, 4, 7], [4, 7], [5, 6, 8], [7]]
        function build(θ)
            θ[1] > 1.0 && throw(DomainError(θ[1], "θ[1] must be at most 1"))
            return ModelSpec(
                NetworkProcess(adj, Exponential(3.0)); progression = _sir(4.0),
                interventions = [Isolation(delay = Exponential(θ[1]), duration = Inf)]
            )
        end
        @test_throws r"parameter 1 enters an intervention" score_function_gradient(
            build, [1.0], _final_size; n_runs = 20, n_initial = 1
        )
    end

    @testset "an intervention holding equal arrays in each build is not refused" begin
        adj = [[2, 3], [1, 3, 4], [1, 2, 5], [2, 5, 6], [3, 4, 7], [4, 7], [5, 6, 8], [7]]
        function build(θ)
            delay = MixtureModel([Exponential(1.0), Exponential(2.0)], [0.5, 0.5])
            return ModelSpec(
                NetworkProcess(adj, Exponential(θ[1])); progression = _sir(4.0),
                interventions = [Isolation(delay = delay, duration = Inf)]
            )
        end
        r = score_function_gradient(build, [2.0], _final_size; n_runs = 50, n_initial = 1)
        @test isfinite(r.gradient[1])
    end

    @testset "keywords that censor the record are refused" begin
        adj = [[2], [1, 3], [2]]
        build(θ) = ModelSpec(NetworkProcess(adj, Exponential(θ[1])); progression = _sir(4.0))
        @test_throws ArgumentError score_function_gradient(build, [3.0], _final_size; n_runs = 3, max_time = 10.0)
        @test_throws ArgumentError score_function_gradient(build, [3.0], _final_size; n_runs = 3, max_cases = 5)
    end

    @testset "stopping rules and generation caps are refused" begin
        adj = [[2], [1, 3], [2]]
        build(θ) = ModelSpec(NetworkProcess(adj, Exponential(θ[1])); progression = _sir(4.0))
        @test_throws r"stopping_rules" score_function_gradient(
            build, [3.0], _final_size; n_runs = 3, stopping_rules = [MaxTime(3.0)]
        )
        @test_throws r"max_generations" score_function_gradient(
            build, [3.0], _final_size; n_runs = 3, max_generations = 2
        )
    end

    @testset "a parameter that enters the progression is refused" begin
        adj = [[2, 3], [1, 3, 4], [1, 2, 5], [2, 5, 6], [3, 4, 7], [4, 7], [5, 6, 8], [7]]
        build(θ) = ModelSpec(
            NetworkProcess(adj, Exponential(θ[1])); progression = _sir(θ[1])
        )
        @test_throws r"parameter 1 enters the progression" score_function_gradient(
            build, [3.0], _final_size; n_runs = 20, n_initial = 1
        )
    end

    @testset "an error other than a domain error in build is not swallowed" begin
        adj = [[2], [1, 3], [2]]
        function build(θ)
            θ[1] isa Float64 && θ[1] > 3.0 && error("bug in build")
            return ModelSpec(NetworkProcess(adj, Exponential(θ[1])); progression = _sir(4.0))
        end
        @test_throws ErrorException score_function_gradient(build, [3.0], _final_size; n_runs = 3)
    end

    @testset "n_runs below two is refused" begin
        build(θ) = ModelSpec(NetworkProcess([[2], [1]], Exponential(θ[1])); progression = _sir(4.0))
        @test_throws ArgumentError score_function_gradient(build, [3.0], _final_size; n_runs = 1)
    end

    @testset "a model without an infection record is refused" begin
        build(θ) = ModelSpec(BranchingProcess(Poisson(θ[1]), Exponential(5.0)))
        @test_throws ArgumentError score_function_gradient(build, [2.0], _final_size; n_runs = 3)
    end

    @testset "a progression that allows reinfection is refused" begin
        sirs = [
            Transition(:recovered; from = :infection, delay = 4.0),
            Transition(:susceptible_again; from = :recovered, delay = 3.0),
        ]
        adj = [[2], [1, 3], [2]]
        homogeneous(θ) = HomogeneousProcess(; transmission_rate = θ[1], population_size = 12)
        network(θ) = NetworkProcess(adj, Exponential(θ[1]))
        for process in (homogeneous, network)
            build(θ) = ModelSpec(process(θ); progression = sirs)
            @test_throws "does not support reinfection" score_function_gradient(
                build, [0.35], _final_size; n_runs = 3, max_generations = nothing
            )
        end
    end

    @testset "build must return a ModelSpec" begin
        @test_throws ArgumentError score_function_gradient(θ -> 1.0, [2.0], _final_size; n_runs = 3)
    end

    @testset "intervention state held in a Dict or Set is compared without error" begin
        @test !EpiBranch._same_fields(Dict(:a => 1.0), Dict(:a => 2.0))
        @test EpiBranch._same_fields(Dict(:a => [1.0]), Dict(:a => [1.0]))
        @test !EpiBranch._same_fields(Dict(:a => 1.0), Dict(:b => 1.0))
        @test EpiBranch._same_fields(Set([:a]), Set([:a]))
    end

    @testset "the fallback asks for ForwardDiff" begin
        @test_throws ArgumentError EpiBranch._loglik_gradient(identity, 1.0)
    end
end
