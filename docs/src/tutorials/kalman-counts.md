# Fitting large daily counts with a Kalman filter

Once daily counts are large, a Gaussian approximation to the branching process gives a calibrated likelihood for the reproduction number R at a cost of tens of microseconds per evaluation, whatever the size of the population or the outbreak. This page builds that filter from the model parameters, fits R to simulated reports, and checks where it stops working: small counts and heavy depletion of susceptibles.

## The model

Infections on day `t` are the cohort `I_t`. Each member of a cohort has an infectiousness drawn from a Gamma distribution with shape `k` and mean `R`, which is what a `NegBin(R, k)` offspring law is. The cohort's total infectiousness `Λ_t` is therefore Gamma with mean `R I_t` and variance `R² I_t / k`. It is spread over later days by the generation time `w`, and the infections on day `t + 1` are Poisson given the infectiousness reaching that day:

```math
I_{t+1} \mid \Lambda \sim \text{Poisson}\Big(\sum_{l=1}^{L} w_l \Lambda_{t+1-l}\Big).
```

The reports `y_t` are a binomial thinning of `I_t` with reporting probability `ρ`.

## The filter

The state is today's infections and the infectiousness of the cohorts of the previous `L - 1` days, where `L` is the largest generation time. A step of the process is linear in this state given R, and its noise has the variance of the Poisson and Gamma laws above. That variance depends on the level of the process, so the filter evaluates it at the current mean rather than treating it as fixed: a joint Gaussian over all days built from [`incidence_moments`](@ref) does not work for this reason, because the variance of a multiplicative process grows with its level. Depletion of susceptibles multiplies R by the fraction of the population still susceptible, which is plugged in from the mean number infected so far. The filter starts from the `n_initial` index cases with no earlier infectiousness.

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
        # Predict: x = (I_t, Λ_{t-1}, …, Λ_{t-L+1}) moves to day t + 1.
        F = zeros(L, L)
        F[1, 1] = w[1] * Rt
        F[1, 2:L] = w[2:L]
        F[2, 1] = Rt
        for l in 3:L
            F[l, l - 1] = 1.0
        end
        # The noise in Λ_t enters the new cohort and the next day's infections.
        B = zeros(L, 2)
        B[1, :] = [w[1], 1.0]
        B[2, 1] = 1.0
        x = F * x
        noise = Diagonal([Rt^2 * level / k, max(x[1], 1.0)])
        P = F * P * F' + B * noise * B'
        # Update with the reports.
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

The log-likelihood over a grid of R values is cheap enough to evaluate densely, and the maximum and the values within 1.92 of it give a point estimate and an approximate 95% interval.

```@example kalman
population = 1e15
grid = range(1.0, 2.0, length = 501)
loglik = [kalman_loglik(reports, R, k, w, ρ, n_initial, population) for R in grid]
inside = grid[loglik .>= maximum(loglik) - 1.92]
(estimate = grid[argmax(loglik)], interval = (first(inside), last(inside)))
```

One evaluation takes this many microseconds, whatever the number of cases:

```@example kalman
1e6 * @elapsed(for _ in 1:1000
    kalman_loglik(reports, 1.5, k, w, ρ, n_initial, population)
end) / 1000
```
 The function can be passed to an optimiser or used as the likelihood in a Turing model.

## Where it is calibrated

A simulation-based calibration check draws R from a prior, simulates reports, computes the posterior over R on a grid and records where the true value falls in it. If the likelihood is calibrated the ranks are uniform, so a 90% interval contains the true value 90% of the time. The grid step of 0.0012 is fine enough for the posterior at 500 initial cases.

```@example kalman
function calibration(n_initial, replicates; population = nothing)
    prior = Uniform(0.8, 2.0)
    ranks = Float64[]
    for i in 1:replicates
        rng = StableRNG(i)
        R = rand(rng, prior)
        y = simulate_reports(R, n_initial, rng; population)
        size = population === nothing ? 1e15 : population
        ll(g) = kalman_loglik(y, g, k, w, ρ, n_initial, size)
        grid = range(minimum(prior), maximum(prior), length = 1001)
        logliks = ll.(grid)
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

With few cases the Gaussian approximation to the Poisson and Gamma laws is poor, the process can go extinct, and the filter is not calibrated: the coverage falls below 0.9 and the ranks are far from uniform.

```@example kalman
calibration(5, 100)
```

For data like this use a method that does not approximate the counts as Gaussian: particle MCMC, which runs the count-level simulation as the process model, or neural posterior estimation trained on simulated reports.

## Heavy depletion

Plugging in susceptible depletion from the mean works while the population is large compared with the outbreak. When the outbreak infects a large share of a small population, the depletion varies between runs, and this variation is not in the filter. Here an outbreak from 50 cases in a population of 2000 is fitted:

```@example kalman
calibration(50, 100; population = 2000)
```

The coverage and the ranks are again off. Fits to epidemics that deplete a large share of the susceptibles need a likelihood that carries the depletion in the state.

## Relation to the analytical moments

[`incidence_moments`](@ref) gives the mean and covariance of the daily incidence of the same process. A joint Gaussian likelihood built from them directly was found not to be calibrated, because the variance of a multiplicative process grows with its level and a single covariance matrix does not follow it. The filter updates the variance as the level is learnt from the reports.
