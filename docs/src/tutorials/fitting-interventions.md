# Fitting under interventions

If the outbreaks you observed were under isolation, fitting the offspring
distribution alone would underestimate R, because isolation ends chains early.
Put the isolation in the model with a [`ModelSpec`](@ref), and EpiBranch
estimates the chain-size likelihood by simulating that model.

The isolation below starts after an exponentially distributed delay from symptom onset (mean 2 days) and stops all onward transmission for 7 days (`duration`), after which the case can transmit again. The incubation period is log-normal with a median of about 4.5 days, and the generation time is exponential with a mean of 5 days.

```@example fitting_interventions
using EpiBranch
using Distributions
using Turing
using StableRNGs

# Posterior median and 95% credible interval of one parameter
function summarise_posterior(posterior, name)
    draws = vec(posterior[name])
    lower, upper = quantile(draws, [0.025, 0.975])
    println("$name: $(round(median(draws), digits = 2)) (95% credible interval " *
            "$(round(lower, digits = 2))–$(round(upper, digits = 2)))")
end

true_R = 2.0
iso = Isolation(delay = Exponential(2.0), duration = 7.0)
clinical = clinical_presentation(incubation_period = LogNormal(1.5, 0.5))
true_model = ModelSpec(BranchingProcess(Poisson(true_R), Exponential(5.0));
    interventions = [iso], attributes = clinical)

ll = loglikelihood(ChainSizes([1, 1, 2, 1, 3, 1, 1, 5, 1, 2]), true_model;
    n_runs = 1000,
    max_cases = 100,
    rng = StableRNG(42))
println("Log-likelihood under isolation: $(round(ll, digits=2))")
```

`n_runs` is the number of simulated chains used to estimate the likelihood: more simulations give a less noisy estimate and take longer. The result is a Monte Carlo estimate. It changes slightly from run to run unless you fix `rng`. `max_cases` stops a simulated chain at 100 cases; a chain that reaches the cap counts as "at least 100 cases". The same model can be passed to both `simulate` and `loglikelihood`: the model you fit is the model you simulate.

The data below are 100 chains simulated under this model with R = 2.0. Each simulated outbreak stops at 50 cases.

```@example fitting_interventions
rng = StableRNG(42)
observed_states = simulate(true_model, 100; max_cases=50, rng=rng)
observed_sizes = chain_statistics(observed_states).size
println("Observed $(length(observed_sizes)) chain sizes under isolation")
println("Mean size: $(round(mean(observed_sizes), digits=1)), " *
        "reaching the 50-case cap: $(count(>=(50), observed_sizes))")
```

With R = 2, isolation stops some chains early, but many still reach the cap.

The model below estimates R from these sizes. Outbreaks still growing when they
reach the cap are counted as "at least 50 cases" rather than exactly 50.
This way the cap does not bias the estimate.

```@example fitting_interventions
@model function intervention_model(data, iso, clinical)
    R ~ LogNormal(0.5, 0.5)
    model = ModelSpec(BranchingProcess(Poisson(R), Exponential(5.0));
        interventions = [iso], attributes = clinical)
    # n_runs: simulated chains per likelihood estimate. A fixed seed reuses the
    # same random numbers for every value of R tried, so differences in the
    # likelihood come from R and not from simulation noise.
    data ~ chain_size_distribution(model;
        max_cases = 50, n_runs = 100, rng = StableRNG(1))
end

# a random walk with standard deviation 0.1 on log R; the first 250 draws are
# dropped while the walk moves away from its starting point
posterior = sample(
    StableRNG(13), intervention_model(observed_sizes, iso, clinical),
    MH(fill(0.01, 1, 1)), 1000; discard_initial = 250, progress=false
)
println("True R = $true_R")
summarise_posterior(posterior, :R)
```

Compare the credible interval with the true R printed above.

!!! note "Choosing a sampler for simulated likelihoods"
    A likelihood estimated by simulation is noisy. NUTS follows the slope of the
    likelihood and cannot be used (Mooncake raises an error). Metropolis-Hastings (`MH`) needs
    only likelihood values. `MH()` with no argument draws each proposal from the prior and accepts few of them; `MH(fill(0.01, 1, 1))` proposes a small step from the current value instead and mixes several times faster. Metropolis-Hastings is slower than NUTS and needs more draws, so check
    convergence as described in [Estimating R and k from counts and chain sizes](inference.md). The fit here is short. Its effective sample size is well below the threshold given there. For an analysis that matters, run more iterations until the effective sample size is in the hundreds. To check `n_runs`, change the seed inside the model
    (`StableRNG(1)` above) and refit: if the estimates move, increase `n_runs`.
    Each likelihood evaluation runs `n_runs` simulations. Fitting takes
    much longer than with an exact formula.

    Changing the seed measures only the Monte Carlo noise. The simulated sizes are smoothed and their sparse upper tail is scored with a fitted geometric tail. This is approximate, and estimates can be biased at small `n_runs`. In a simulation-based calibration of this model, `n_runs = 100` with 1,000 iterations gave intervals that were too narrow: only 78% of the 90% intervals contained the true R. The fit here demonstrates the method and is not calibrated. Before trusting a fit, compare it with one from a larger `n_runs`, or with an exact formula where one exists.

    For an analysis, use a larger `n_runs` (a few hundred) with more iterations, and check the intervals by simulation-based calibration.
