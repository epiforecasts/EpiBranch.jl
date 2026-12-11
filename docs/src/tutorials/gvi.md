# Fitting summaries of a network simulation

A large network model has no cheap likelihood once its interventions depend on who infected whom, and rejection ABC needs many simulations for each fit. This page fits a model to a summary statistic of the outbreak, the final size, by generalised variational inference (GVI, [Fisher et al.](https://arxiv.org/abs/2509.03303) apply it to agent-based models). GVI replaces the likelihood in a variational objective with a loss on the summary, so it needs no likelihood and does not assume that the model is right. The gradient of the loss with respect to the parameters comes from [`score_function_gradient`](@ref), which needs ForwardDiff.

The method gives an approximation, and the page checks it. Section "Checking calibration" repeats the fit on datasets with a known parameter and compares the coverage of the intervals with that of ABC on the same network.

## The model and the data

An outbreak on a small-world network of 300 people, with an exponential contact interval whose log mean is the parameter `θ`. The data are the fraction of the population infected, for an outbreak with a true mean of 14 days. The parameter has a `Normal(log 15, 0.5)` prior.

```@example gvi
using EpiBranch, Distributions, Graphs, ForwardDiff, StableRNGs, Random, Statistics

N = 300
g = watts_strogatz(N, 6, 0.1; rng = StableRNG(5))
build(θ) = ModelSpec(NetworkProcess(g, Exponential(exp(θ[1])));
    progression = [
        Transition(:infectious; from = :infection, delay = LogNormal(0.5, 0.3)),
        Transition(:recovered; from = :infectious, delay = 5.0, terminal = true)])
final_size(state) = count(ind -> isfinite(ind.infection_time), individuals(state)) / N
simulate_size(θ, rng) = final_size(simulate(build([θ]); n_initial = 5, rng))

prior_mean, prior_sd = log(15.0), 0.5
s_obs = simulate_size(log(14.0), Xoshiro(11))
```

## The objective

The variational family is a normal distribution `q` for `θ` with mean `m` and standard deviation `σ`. GVI minimises

```
E_q[ ℓ(θ) ] + KL(q ‖ prior),    ℓ(θ) = E_sim[ (s(θ) − s_obs)² ] / (2h²),
```

where `s(θ)` is the final size of a simulation at `θ` and the bandwidth `h` sets how closely the summary must match. The loss is the expected squared distance to the observed summary, so `ℓ(θ)` is an expectation over simulations and its gradient is what `score_function_gradient` estimates, with the squared distance as the outcome. Writing `θ = m + σε` with `ε` standard normal moves the gradient inside the expectation over `q`. The loop below takes Adam steps on `m` and `log σ`, and returns the average of the second half of the path, which damps the noise in the gradient estimates.

```@example gvi
h = 0.1

function fit_gvi(s_obs; steps = 80, draws = 4, n_runs = 30, seed = 1)
    m, ρ = prior_mean, log(0.3)
    momentum, scale = zeros(2), zeros(2)
    rng = Xoshiro(seed)
    path = Matrix{Float64}(undef, steps, 2)
    for t in 1:steps
        σ = exp(ρ)
        ε = randn(rng, draws)
        loss_gradients = map(ε) do e
            score_function_gradient(build, [m + σ * e], s -> (final_size(s) - s_obs)^2 / (2h^2);
                n_runs, seed = seed * 100_000 + t * 1_000, n_initial = 5).gradient[1]
        end
        gradient = [
            mean(loss_gradients) + (m - prior_mean) / prior_sd^2,
            mean(loss_gradients .* σ .* ε) + σ^2 / prior_sd^2 - 1]
        momentum .= 0.9 .* momentum .+ 0.1 .* gradient
        scale .= 0.999 .* scale .+ 0.001 .* gradient .^ 2
        step = (momentum ./ (1 - 0.9^t)) ./ (sqrt.(scale ./ (1 - 0.999^t)) .+ 1e-8)
        m -= 0.08 * step[1]
        ρ -= 0.08 * step[2]
        path[t, :] = [m, ρ]
    end
    second_half = path[(steps ÷ 2 + 1):end, :]
    return (; m = mean(second_half[:, 1]), σ = exp(mean(second_half[:, 2])))
end

q = fit_gvi(s_obs)
exp.(q.m .+ q.σ .* [-1.645, 0.0, 1.645])    # 90% interval and median of the mean contact interval
```

## ABC on the same network

Rejection ABC draws `θ` from the prior, simulates the final size at each, and keeps the draws whose summary is closest to the observed one. It makes thousands of simulations for each fit, where the GVI fit above made a few thousand in total, with a gradient.

```@example gvi
function fit_abc(s_obs; n_draws = 3000, keep = 0.05, seed = 3)
    rng = Xoshiro(seed)
    θ = prior_mean .+ prior_sd .* randn(rng, n_draws)
    distance = [abs(simulate_size(t, Xoshiro(seed * 10^6 + i)) - s_obs) for (i, t) in enumerate(θ)]
    return θ[distance .<= quantile(distance, keep)]
end

accepted = fit_abc(s_obs)
exp.(quantile(accepted, [0.05, 0.5, 0.95]))
```

The two intervals should be close. Neither targets the exact posterior of the model: both condition on a summary, and the squared loss also rewards a `θ` whose final size varies little.

## Checking calibration

A fit to a summary is calibrated if its 90% intervals contain the true parameter in about 90% of datasets drawn from the model. The check draws the true parameter from the prior, simulates a dataset, fits it both ways and records whether each interval covers the truth. The replicates are few so that the page runs quickly, and the coverage that comes out is correspondingly noisy.

```@example gvi
function coverage(replicates)
    covered = zeros(Bool, replicates, 2)
    width = zeros(replicates, 2)
    for r in 1:replicates
        rng = Xoshiro(500 + r)
        θ_true = prior_mean + prior_sd * randn(rng)
        s = simulate_size(θ_true, rng)
        fit = fit_gvi(s; seed = r)
        bounds = [fit.m .+ fit.σ .* [-1.645, 1.645], quantile(fit_abc(s; n_draws = 2000, seed = r), [0.05, 0.95])]
        for (j, b) in enumerate(bounds)
            covered[r, j] = b[1] <= θ_true <= b[2]
            width[r, j] = b[2] - b[1]
        end
    end
    return (; coverage = vec(mean(covered; dims = 1)), width = vec(mean(width; dims = 1)))
end

coverage(12)    # GVI first, then ABC
```

Read the two coverages against 0.9, allowing for the binomial noise of so few replicates (a standard error of about 0.09). An interval whose coverage is well below 0.9 is too narrow. With the seeds here, the GVI intervals cover the truth less often than the ABC intervals, and the two have similar widths, so at `h = 0.1` GVI is not calibrated by this check: its intervals are misplaced as well as, possibly, too narrow. A fit used for inference needs many more replicates, and a bandwidth `h` chosen so that coverage is right: a smaller `h` narrows the intervals and a larger one widens them.

!!! warning "What this method does not do"
    The result depends on the summary and on `h`, and different summaries constrain different parameters: the final size alone says little about a parameter that does not change it. The score-function gradient is noisy, so the fit takes the average of the second half of the path and has a Monte Carlo error that the page does not report. `score_function_gradient` supports `NetworkProcess` and `HouseholdProcess` models whose likelihood [`infection_likelihood_compatible`](@ref) accepts, so it does not apply under [`SourceTracing`](@ref) or contact tracing.
