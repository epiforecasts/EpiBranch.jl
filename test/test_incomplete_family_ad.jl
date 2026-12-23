using Distributions
using ForwardDiff
using FiniteDifferences
using Random

@testset "Gamma-family cdf and survival function take dual numbers" begin
    central = central_fdm(5, 1)
    families = (
        "Gamma" => (a, b) -> Gamma(a, b),
        "Erlang" => (a, b) -> Erlang(3, b),
        "InverseGamma" => (a, b) -> InverseGamma(a, b),
        "Beta" => (a, b) -> Beta(a, b),
        "BetaPrime" => (a, b) -> BetaPrime(a, b),
        "FDist" => (a, b) -> FDist(a, b),
        "Chisq" => (a, b) -> Chisq(a),
        "Chi" => (a, b) -> Chi(a),
    )
    for (name, make) in families
        @testset "$name" begin
            for t in (0.15, 0.6, 2.5), θ in ([1.7, 0.9], [2.4, 1.3])
                t = name == "Beta" ? min(t, 0.9) : t
                for f in (cdf, ccdf, logcdf, logccdf)
                    value(θ) = f(make(θ[1], θ[2]), t)
                    dual = [ForwardDiff.Dual(θ[1], 1.0, 0.0), ForwardDiff.Dual(θ[2], 0.0, 1.0)]
                    @test ForwardDiff.value(value(dual)) ≈ value(θ) rtol = 1.0e-12
                    @test ForwardDiff.gradient(value, θ) ≈ grad(central, value, θ)[1] rtol = 1.0e-5
                    # a dual time with plain parameters
                    d = make(θ[1], θ[2])
                    @test ForwardDiff.derivative(s -> f(d, s), t) ≈ central(s -> f(d, s), t) rtol = 1.0e-5
                    # time and parameters together
                    both(x) = f(make(x[1], x[2]), x[3])
                    x = [θ; t]
                    @test ForwardDiff.gradient(both, x) ≈ grad(central, both, x)[1] rtol = 1.0e-5
                end
            end
        end
    end

    @testset "values and edges" begin
        g(θ) = logccdf(Gamma(2.0, θ[1]), 40.0)
        @test ForwardDiff.gradient(g, [1.5]) ≈ grad(central, g, [1.5])[1] rtol = 1.0e-5
        for t in (400.0, 4000.0)
            deep(θ) = logccdf(Gamma(2.0, θ[1]), t)
            @test ForwardDiff.gradient(deep, [1.5]) ≈ grad(central, deep, [1.5])[1] rtol = 1.0e-5
        end
        @test ForwardDiff.derivative(s -> cdf(Gamma(2.0, s), 0.0), 1.0) == 0
        @test ForwardDiff.derivative(s -> logccdf(Gamma(2.0, s), 0.0), 1.0) == 0
        @test ForwardDiff.derivative(s -> ccdf(Beta(2.0, s), 1.5), 1.0) == 0
        @test logccdf(Beta(2.0, ForwardDiff.Dual(1.0, 1.0)), 1.5) == -Inf
    end

    @testset "second derivatives" begin
        f(θ) = logccdf(Gamma(θ[1], θ[2]), 2.0)
        H = ForwardDiff.hessian(f, [2.0, 1.5])
        reference = FiniteDifferences.jacobian(central_fdm(5, 1), θ -> ForwardDiff.gradient(f, θ), [2.0, 1.5])[1]
        @test H ≈ reference rtol = 1.0e-4
    end

    @testset "a Gamma contact interval in the pairwise likelihood" begin
        sir(ip) = [Transition(:recovered; from = :infection, delay = ip, terminal = true)]
        adj = [[mod1(i - 1, 8), mod1(i + 1, 8)] for i in 1:8]
        m(θ) = ModelSpec(NetworkProcess(adj, Gamma(2.0, θ[1])); progression = sir(4.0))
        data = network_infections(simulate(m([1.5]); rng = Xoshiro(1), n_initial = 1), m([1.5]))
        ll(θ) = loglikelihood(data, m(θ))
        @test isfinite(ll([1.5]))
        @test ForwardDiff.gradient(ll, [1.5]) ≈ grad(central, ll, [1.5])[1] rtol = 1.0e-4
    end
end
