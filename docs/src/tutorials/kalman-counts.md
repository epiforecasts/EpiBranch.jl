# Fitting large daily counts with a Kalman filter

A Gaussian approximation to the branching process gives a likelihood for the reproduction number R from large daily counts at a cost of tens of microseconds per evaluation. This page builds that filter from the model parameters, fits R to simulated reports, and checks where it stops working: small counts and heavy depletion of susceptibles.

## The model

Infections on day `t` are the cohort `I_t`. Each member of a cohort has an infectiousness drawn from a Gamma distribution with shape `k` and mean `R`, as for a `NegBin(R, k)` offspring law. The cohort's total infectiousness `Λ_t` is Gamma with mean `R I_t` and variance `R² I_t / k`. It is spread over later days by the generation time `w`, and the infections on day `t + 1` are Poisson given the infectiousness reaching that day:

```math
I_{t+1} \mid \Lambda \sim \text{Poisson}\Big(\sum_{l=1}^{L} w_l \Lambda_{t+1-l}\Big).
```

The reports `y_t` are a binomial thinning of `I_t` with reporting probability `ρ`.

## The filter

The state is today's infections and the infectiousness of the cohorts of the previous `L - 1` days, where `L` is the largest generation time. A step of the process is linear in this state given R, and its noise has the variance of the Poisson and Gamma laws above. The filter evaluates that variance at the current mean. Depletion of susceptibles multiplies R by the fraction of the population still susceptible, taken from the mean number infected so far. The filter starts from the `n_initial` index cases with no earlier infectiousness.

```@example kalman
using EpiBranch, Distributions, StableRNGs, Statistics, LinearAlgebra

function kalman_loglik(y, R, k, w, ρ, n_initial, population)
    L = length(w)
    x = zeros(L)
    x[1] = n_initial
    P = zeros(L, L)
    infected = float(n_initial)
    loglik = 0.0
    for t in eachindex(y)
        Rt = R * max(population - infected, 0.0) / population
        level = max(x[1], 1.0)
        F = zeros(L, L)
        F[1, 1] = w[1] * Rt
        F[1, 2:L] = w[2:L]
        F[2, 1] = Rt
        for l in 3:L
            F[l, l - 1] = 1.0
        end
        B = zeros(L, 2)
        B[1, :] = [w[1], 1.0]
        B[2, 1] = 1.0
        x = F * x
        noise = Diagonal([Rt^2 * level / k, max(x[1], 1.0)])
        P = F * P * F' + B * noise * B'
        S = ρ^2 * P[1, 1] + ρ * (1 - ρ) * max(x[1], 1.0)
        innovation = y[t] - ρ * x[1]
        loglik += -0.5 * (log(2π * S) + innovation^2 / S)
        gain = ρ .* P[:, 1] ./ S
        x = x .+ gain .* innovation
        P = P - gain * (ρ .* P[1, :])'
        x[1] = max(x[1], 0.0)
        infected += x[1]
    end
    return loglik
end
```

## Fitting R to simulated reports

A model with a four-day generation time is simulated from 50 initial cases, and the daily infections are thinned to reports. The population is unlimited, so the susceptible fraction is one.

```@example kalman
generation_time = DiscreteNonParametric(1:4, [0.1, 0.4, 0.3, 0.2])
w = probs(generation_time)
k = 0.5
ρ = 0.5
n_initial = 50

function simulate_reports(R, n_initial, rng; days = 20, population = nothing)
    model = if population === nothing
        BranchingProcess(NegBin(R, k), generation_time)
    else
        BranchingProcess(NegBin(R, k), generation_time; population = Population(population))
    end
    state = simulate(
        model; n_initial, max_time = days, max_cases = nothing,
        max_generations = nothing, rng
    )
    return [rand(rng, Binomial(c, ρ)) for c in state.counts[2:end]]
end

reports = simulate_reports(1.5, n_initial, StableRNG(1))
reports[1:10]
```

The log-likelihood is cheap enough to evaluate densely over a grid of R values. The maximum gives a point estimate, and the values within 1.92 of it give an approximate 95% interval.

```@example kalman
population = 1e15
grid = range(1.0, 2.0, length = 501)
loglik = [kalman_loglik(reports, R, k, w, ρ, n_initial, population) for R in grid]
inside = grid[loglik .>= maximum(loglik) - 1.92]
(estimate = grid[argmax(loglik)], interval = (first(inside), last(inside)))
```

One evaluation takes this many microseconds:

```@example kalman
1e6 * @elapsed(for _ in 1:1000
    kalman_loglik(reports, 1.5, k, w, ρ, n_initial, population)
end) / 1000
```

The function can be passed to an optimiser or used as the likelihood in a Turing model.

## Where it is calibrated

A simulation-based calibration check draws R from a prior, simulates reports, computes the posterior over R on a grid and records where the true value falls in it. If the likelihood is calibrated the ranks are uniform, so a 90% interval contains the true value 90% of the time.

```@example kalman
function calibration(n_initial, replicates; population = nothing)
    prior = Uniform(0.8, 2.0)
    ranks = Float64[]
    for i in 1:replicates
        rng = StableRNG(hash((:calibration, i)))
        R = rand(rng, prior)
        y = simulate_reports(R, n_initial, rng; population)
        size = population === nothing ? 1e15 : population
        grid = range(minimum(prior), maximum(prior), length = 1001)
        logliks = [kalman_loglik(y, g, k, w, ρ, n_initial, size) for g in grid]
        posterior = exp.(logliks .- maximum(logliks))
        posterior ./= sum(posterior)
        push!(ranks, sum(posterior[grid .< R]))
    end
    counts = [count(r -> (j - 1) / 10 <= r < j / 10, ranks) for j in 1:10]
    return (
        chisq = sum((counts .- replicates / 10) .^ 2 ./ (replicates / 10)),
        coverage_90 = mean(0.05 .< ranks .< 0.95)
    )
end

(initial_50 = calibration(50, 100), initial_500 = calibration(500, 100))
```

With ten bins the χ² statistic has nine degrees of freedom, so values near 9 are what a calibrated likelihood gives, and the coverage is near 0.9. A more precise check uses more replicates.

## Small counts

With few cases the filter is not calibrated: the coverage falls below 0.9 and the ranks are far from uniform.

```@example kalman
calibration(5, 100)
```

For small counts use particle MCMC or neural posterior estimation.

## Heavy depletion

The filter takes susceptible depletion from the mean and ignores variation in depletion between runs. Here an outbreak from 50 cases in a population of 2000 is fitted:

```@example kalman
calibration(50, 100; population = 2000)
```

The coverage and the ranks are again off. Epidemics that deplete a large share of the susceptibles need a likelihood that carries the depletion in the state.

## Relation to the analytical moments

[`incidence_moments`](@ref) gives the mean and covariance of the daily incidence of the same process. A joint Gaussian likelihood built directly from them was not calibrated. The filter instead updates the variance as the level is learnt from the reports.
