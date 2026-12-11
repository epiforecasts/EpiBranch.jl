# Inference

What can you learn about R and the dispersion k from outbreak data? This page
estimates them from three kinds of data:

| Data | What you observe | Typical source | Estimates |
|:-----|:-----------------|:---------------|:----------|
| Offspring counts ([`OffspringCounts`](@ref)) | the number of secondary cases each case caused | contact tracing that links infectors to infectees | R and k |
| Chain sizes ([`ChainSizes`](@ref)) | the final number of cases in each cluster, but not who infected whom | cluster investigations, imported cases and their clusters | R, and k given enough clusters |
| Chain lengths ([`ChainLengths`](@ref)) | the number of generations in each cluster | generation-linked tracing data | R |

`NegBin(R, k)` is the negative binomial offspring distribution with mean R and
dispersion k; smaller k means more superspreading.

How the likelihood is calculated depends on the model:

- No interventions: for Poisson and negative binomial offspring the
  likelihood has an exact formula. It is fast, and any fitting method works.
  Chain sizes assume each cluster has finished growing, which in practice
  means R < 1 or clusters observed long after they ended.
- Interventions in the model: if cases are isolated or contacts traced,
  observed chains are shorter than the offspring distribution alone implies,
  and the chain-size likelihood has to be estimated by simulating the whole
  model. This is slower, the estimate is noisy, and Bayesian fitting needs a
  sampler that copes with that (see [Inference under interventions](@ref)).

You can fit by maximum likelihood, which gives a point estimate with a
**confidence interval** from the profile likelihood (much as you would use
`optim()` and profiling in R), or by Bayesian inference, which gives a posterior
distribution with **credible intervals** (as with Stan or brms). Both use the
same likelihood, so the estimates can be compared directly.

!!! note
    The examples use [Turing.jl](https://turinglang.org) for Bayesian
    inference and maximum likelihood, and
    [ProfileLikelihood.jl](https://github.com/SciML/ProfileLikelihood.jl) for
    confidence intervals. Neither is installed with EpiBranch; add them with
    `using Pkg; Pkg.add(["Turing", "ProfileLikelihood", "OptimizationOptimJL"])`.

```@example inference
using EpiBranch
using Distributions
using Turing
using StableRNGs
```

## From offspring counts

The simplest case: you observe how many secondary cases each case caused. The
data below are 50 such counts drawn from a negative binomial with R = 0.8 and
k = 0.5. Fifty cases is few for estimating k, as the intervals below show.

```@example inference
rng = StableRNG(42)  # a fixed seed makes the results reproducible
true_R, true_k = 0.8, 0.5
data = rand(rng, NegBin(true_R, true_k), 50)
println("Observed offspring counts: mean=$(round(mean(data), digits=2)), var=$(round(var(data), digits=2))")
```

The variance is well above the mean, the sign of overdispersion.

### Writing the model in Turing

A Turing model is a Julia function marked with `@model`. Each line with `~`
reads "is distributed as". A line with a parameter on the left gives its
prior; a line with the data on the left gives the likelihood, like a sampling
statement in Stan:

```@example inference
@model function offspring_model(data)
    R ~ LogNormal(0.0, 1.0)  # prior: R log-normal with median 1
    k ~ Exponential(1.0)     # prior: k exponential with mean 1
    # likelihood: each count follows the offspring distribution NegBin(R, k)
    data ~ offspring_distribution(BranchingProcess(NegBin(R, k)))
end
```

[`offspring_distribution`](@ref) gives the distribution of secondary cases per
case under a model; [`chain_size_distribution`](@ref) and
[`chain_length_distribution`](@ref) do the same for chain sizes and lengths, and
are used in the same place below.

!!! warning "Offspring counts and interventions"
    `offspring_distribution` of a bare process describes secondary cases
    without interventions. Given a [`ModelSpec`](@ref), it applies the
    interventions that have a closed-form effect on the offspring
    distribution: `Isolation` and a [`MassVaccination`](@ref) campaign that is
    already complete before the simulation starts. It throws an error for
    interventions without one, such as contact tracing and its quarantine (see
    [Analytical results](analytical.md)). If your offspring counts come from a
    period with interventions in place, the R you estimate from the bare
    process is the R under those interventions.

### Maximum likelihood

`maximum_likelihood` ignores the priors and finds the values of R and k that
make the data most likely, as `optim()` would in R:

```@example inference
fit_ml = maximum_likelihood(StableRNG(5), offspring_model(data))
est = NamedTuple(fit_ml.params)  # the estimates, by parameter name
println("Maximum-likelihood estimate: R=$(round(est.R, digits=2)), k=$(round(est.k, digits=2))")
```

### Confidence intervals from the profile likelihood

[ProfileLikelihood.jl](https://github.com/SciML/ProfileLikelihood.jl) gives
profile-likelihood confidence intervals. For each parameter in turn it fixes
the parameter at a range of values, maximises the likelihood over the others,
and keeps the values where the log-likelihood is within 1.92 of its maximum
(1.92 is half the 95% quantile of a χ² distribution with one degree of
freedom). It needs the log-likelihood as a function of a parameter vector;
here that function calls EpiBranch's `loglikelihood` directly. Working with
log R and log k keeps both parameters positive and spreads the profile evenly
over several orders of magnitude of k.

```@example inference
using ProfileLikelihood, OptimizationOptimJL

# The log-likelihood, with θ = [log R, log k] (Julia counts from 1, as R does)
negbin_loglik(θ, data) = loglikelihood(data, NegBin(exp(θ[1]), exp(θ[2])))

function negbin_problem(data)
    return LikelihoodProblem(
        negbin_loglik, [0.0, 0.0];  # start from log R = log k = 0, i.e. R = k = 1
        data = data,
        syms = [:log_R, :log_k],    # names for the two parameters
        # the optimiser needs the slope of the log-likelihood; compute it automatically
        f_kwargs = (adtype = AutoForwardDiff(),),
        # search R between 0.01 and 10 and k between 0.01 and 100
        prob_kwargs = (lb = log.([0.01, 0.01]), ub = log.([10.0, 100.0]))
    )
end

function print_intervals(prob)
    sol = mle(prob, Optim.LBFGS())  # maximise, like optim(method = "L-BFGS-B")
    prof = profile(prob, sol; confidence_interval_method = :extrema)
    for (name, sym) in ((:R, :log_R), (:k, :log_k))
        ci = get_confidence_intervals(prof, sym)
        # back-transform from the log scale
        println("$name: $(round(exp(sol[sym]), digits = 2)) (95% confidence interval " *
                "$(round(exp(ci.lower), digits = 2))–$(round(exp(ci.upper), digits = 2)))")
    end
end

print_intervals(negbin_problem(OffspringCounts(data)))
```

Both intervals should contain the values used to simulate the data (R = 0.8,
k = 0.5). The same function works for chain sizes; only the data change:

```@example inference
# 200 chains from NegBin(R=0.6, k=0.2)
chain_sizes = rand(StableRNG(1), chain_size_distribution(NegBin(0.6, 0.2)), 200)
print_intervals(negbin_problem(ChainSizes(chain_sizes)))
```

!!! note "k often has no upper limit"
    With limited data, the confidence interval for k is often not bounded
    above: the data cannot rule out little or no superspreading. As k grows the
    negative binomial approaches a Poisson distribution and the likelihood
    levels off. The profile for k then stays within 1.92 of its maximum all the
    way up. The upper bound on k given to `LikelihoodProblem` (k = 100 above,
    where the offspring distribution is close to Poisson) then caps the
    interval. Read an interval whose upper end equals that bound as "k is at
    least the lower end". With `confidence_interval_method = :extrema` the
    profile reports the bound in this case; the default method can wrongly
    report the maximum-likelihood estimate as the upper end instead.

A parametric bootstrap gives intervals too: simulate many datasets of the same
size from the fitted model with `simulate`, refit each one, and take quantiles
of the estimates. It needs one fit per dataset, and with few data many of the
refitted estimates of k sit at the upper bound.

### Bayesian estimation

`sample` draws from the posterior distribution. `NUTS()` is the No-U-Turn
Sampler, the same algorithm Stan uses. The call below runs four chains of 1,000
draws each, one after another (`MCMCSerial()`):

```@example inference
posterior = sample(StableRNG(11), offspring_model(data), NUTS(), MCMCSerial(), 1000, 4;
    progress = false)

# Posterior median and 95% credible interval of one parameter
function summarise_posterior(posterior, name)
    draws = vec(posterior[name])
    lower, upper = quantile(draws, [0.025, 0.975])
    println("$name: $(round(median(draws), digits = 2)) (95% credible interval " *
            "$(round(lower, digits = 2))–$(round(upper, digits = 2)))")
end

summarise_posterior(posterior, :R)
summarise_posterior(posterior, :k)
```

Before using the estimates, check that the sampler has converged. For each
parameter, `rhat` (R-hat) should be close to 1, say below 1.01, when the chains
agree, and the effective sample sizes `ess_bulk` and `ess_tail` should be in the
hundreds at least:

```@example inference
using Turing.FlexiChains: rhat, ess
for name in (:R, :k)
    println("$name: rhat = $(round(rhat(posterior[name]), digits = 3)), " *
            "ess_bulk = $(round(Int, ess(posterior[name]; kind = :bulk))), " *
            "ess_tail = $(round(Int, ess(posterior[name]; kind = :tail)))")
end
```

`maximum_a_posteriori` gives the posterior mode in the same way that
`maximum_likelihood` gives the maximum-likelihood estimate.

### Case-level covariates

The number of secondary cases a case causes often depends on its own
characteristics: the setting of exposure, age, or time of infection. The data
below have one binary covariate `x` (household or community exposure), and
each case's R depends on it through a log link,
log(R) = β0 + β1 × x. The dot in `exp.(...)`, `.+` and `.*` applies the
operation to every element, as R's vectorised arithmetic does.

```@example inference
rng_cov = StableRNG(7)
x = rand(rng_cov, 0:1, 100)  # household (1) or community (0) exposure
β0_true, β1_true, k_true = -0.3, 0.8, 0.6
R_true = exp.(β0_true .+ β1_true .* x)  # each case's R
y = [rand(rng_cov, NegBin(R, k_true)) for R in R_true]  # one count per case
```

Passing a vector of offspring distributions, one per case, evaluates each count
against its own distribution:

```@example inference
ll = loglikelihood(OffspringCounts(y), NegBin.(R_true, k_true))
println("Log-likelihood at the true values: $(round(ll, digits = 2))")
```

To fit β0, β1 and k, combine the per-case distributions with
`product_distribution` (from Distributions.jl) so that one `~` line covers all
the counts:

```@example inference
@model function offspring_covariate_model(x, y)
    β0 ~ Normal(0.0, 2.0)  # log R in community exposure
    β1 ~ Normal(0.0, 2.0)  # log ratio of R, household vs community
    k ~ Exponential(1.0)
    y ~ product_distribution(NegBin.(exp.(β0 .+ β1 .* x), k))
end

fit_cov = maximum_likelihood(StableRNG(8), offspring_covariate_model(x, y))
est_cov = NamedTuple(fit_cov.params)
println("Maximum-likelihood estimate: β0=$(round(est_cov.β0, digits=2)), " *
        "β1=$(round(est_cov.β1, digits=2)), k=$(round(est_cov.k, digits=2))")
println("R ratio, household vs community: $(round(exp(est_cov.β1), digits = 2)) " *
        "(true $(round(exp(β1_true), digits = 2)))")
```

`exp(β1)` is the ratio of the mean number of secondary cases after household
exposure to that after community exposure.

### Data that only include cases who infected someone

Some contact-tracing data list only cases with at least one secondary case.
Fitting these as if they were all cases would overestimate R. Truncate each
offspring distribution at 1 so that the likelihood allows for the missing
zeros:

```@example inference
spreaders = y .> 0  # cases with at least one secondary case
truncated_offspring = truncated.(NegBin.(R_true[spreaders], k_true), 1, Inf)
ll = loglikelihood(OffspringCounts(y[spreaders]), truncated_offspring)
println("Log-likelihood of the spreaders only: $(round(ll, digits = 2))")
```

## From chain sizes

When you observe the final size of each cluster but not who infected whom:

```@example inference
# Simulate 200 chains from a Poisson process with R = 0.7
rng = StableRNG(42)
true_R = 0.7
model = BranchingProcess(Poisson(true_R))
states = simulate(model, 200; rng = rng)
sizes = chain_statistics(states).size
println("Observed $(length(sizes)) chain sizes, mean=$(round(mean(sizes), digits=2))")
```

### Maximum likelihood

With one parameter, a grid is enough: compute the log-likelihood over a range
of R and take the highest. The same grid traces the likelihood profile: the
values of R within 1.92 of the maximum give a 95% confidence interval.

```@example inference
data = ChainSizes(sizes)
R_grid = 0.05:0.01:0.95  # R from 0.05 to 0.95 in steps of 0.01
ll_grid = [loglikelihood(data, Poisson(R)) for R in R_grid]
R_mle = R_grid[argmax(ll_grid)]
R_ci = extrema(R_grid[ll_grid .>= maximum(ll_grid) - 1.92])
println("Maximum-likelihood estimate: R=$(round(R_mle, digits=2)) " *
        "(95% confidence interval $(round(R_ci[1], digits=2))–$(round(R_ci[2], digits=2)))")
```

### Bayesian estimation

```@example inference
@model function chain_size_model(data)
    R ~ Beta(2, 2)  # prior on (0, 1): assumes R < 1
    data ~ chain_size_distribution(BranchingProcess(Poisson(R)))
end

posterior = sample(StableRNG(12), chain_size_model(sizes), NUTS(), 1000; progress=false)
println("True R = $true_R")
summarise_posterior(posterior, :R)
```

The `Beta(2, 2)` prior only allows R < 1. That suits clusters known to have
died out by themselves, but it forces the estimate below 1. If R might be above
1, use a prior that allows it, and account for clusters that may still be
growing with `prob_concluded` (the probability that each cluster has finished),
passed to `chain_size_distribution`.

## Comparing data types

Offspring counts and chain sizes from the same process should give similar
estimates of R:

```@example inference
rng = StableRNG(42)
true_R = 0.6

# Offspring counts
offspring_data = rand(rng, Poisson(true_R), 100)

# Chain sizes
model = BranchingProcess(Poisson(true_R))
states = simulate(model, 200; rng=StableRNG(99))
size_data = ChainSizes(chain_statistics(states).size)

R_offspring = mean(offspring_data)  # for Poisson counts the MLE is the sample mean
R_grid = 0.05:0.01:0.95
R_chains = R_grid[argmax([loglikelihood(size_data, Poisson(R)) for R in R_grid])]
println("From offspring counts: R=$(round(R_offspring, digits=2))")
println("From chain sizes:     R=$(round(R_chains, digits=2))")
println("True:                 R=$true_R")
```

The two estimates differ from each other and from the true value through
sampling variation alone; with more data both would move closer to it. Because the log-likelihoods of
independent datasets add up, you can also fit both together by adding the two
`loglikelihood` values, or by putting both `~` lines in one Turing model.

## From a case time series

A count of new cases per day or week has no exact likelihood under a branching process, and EpiBranch has no closed-form likelihood for one. [`SignalSeries`](@ref) and [`SignalData`](@ref) calculate the likelihood of an observed series given one simulated outbreak, with a measurement density of your choosing, at the cost of simulating for each likelihood evaluation. The particle filter in [Filtering an outbreak over time](@ref) below follows an outbreak through a simulated model. To check a fit against the series, [`incidence_moments`](@ref) gives the mean and covariance of the counts the fitted model produces.

## Inference under interventions

If the outbreaks you observed were under isolation, fitting the offspring
distribution alone would underestimate R, because isolation ends chains early.
Put the isolation in the model with a [`ModelSpec`](@ref), and EpiBranch
estimates the chain-size likelihood by simulating that model.

The data below are 100 chains simulated under isolation with R = 2.0. Each
case is isolated after an exponentially distributed delay from symptom onset
(mean 2 days) for 7 days (`duration`), after which they can transmit again;
the incubation period is log-normal with a median of about 4.5 days, and the
generation time exponential with a mean of 5 days. Each simulated outbreak
stops at 50 cases.

```@example inference
rng = StableRNG(42)
true_R = 2.0
iso = Isolation(delay=Exponential(2.0), duration = 7.0)
clinical = clinical_presentation(incubation_period=LogNormal(1.5, 0.5))
true_model = ModelSpec(BranchingProcess(Poisson(true_R), Exponential(5.0));
    interventions=[iso], attributes=clinical)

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

```@example inference
@model function intervention_model(data, iso, clinical)
    R ~ LogNormal(0.5, 0.5)
    model = ModelSpec(BranchingProcess(Poisson(R), Exponential(5.0));
        interventions = [iso], attributes = clinical)
    # n_sim: simulated chains per likelihood estimate. A fixed seed reuses the
    # same random numbers for every value of R tried, so differences in the
    # likelihood come from R and not from simulation noise.
    data ~ chain_size_distribution(model;
        max_cases = 50, n_sim = 300, rng = StableRNG(1))
end

# a random walk with standard deviation 0.1 on log R; the first 500 draws are
# dropped while the walk moves away from its starting point
posterior = sample(
    StableRNG(13), intervention_model(observed_sizes, iso, clinical),
    MH(fill(0.01, 1, 1)), 2000; discard_initial = 500, progress=false
)
println("True R = $true_R")
summarise_posterior(posterior, :R)
```

In this run the 95% credible interval contains the true R, despite the
isolation and the cap on outbreak size.

!!! note "Choosing a sampler for simulated likelihoods"
    A likelihood estimated by simulation is noisy. NUTS follows the slope of the
    likelihood and cannot be used (Mooncake raises an error). Metropolis-Hastings (`MH`) needs
    only likelihood values. `MH()` with no argument draws each proposal from the prior and accepts few of them; `MH(fill(0.01, 1, 1))` proposes a small step from the current value instead and mixes several times faster. Metropolis-Hastings is slower than NUTS and needs more draws, so check
    convergence as above. The fit here keeps fewer than 100 effective draws of R from 2,000, below that guide, as only about one proposal in nine is accepted. The calibration check below shows its intervals are right with these settings, but for an analysis that matters, run more iterations until the effective sample size is in the hundreds. To check `n_sim`, change the seed inside the model
    (`StableRNG(1)` above) and refit: if the estimates move, increase `n_sim`.
    Each likelihood evaluation runs `n_sim` simulations, and fitting takes
    much longer than with an exact formula.

    Changing the seed measures only the Monte Carlo noise. The simulated sizes are smoothed and their sparse upper tail is scored with a fitted geometric tail. This is approximate, and estimates can be biased at small `n_sim`. Compare with a larger `n_sim`, or with an exact formula on a case that has one, before trusting a fit.

    The settings above were checked by simulation-based calibration: 200 sets of 100 chains, each simulated with R drawn from the prior and fitted as above. With `n_sim = 300` and 2,000 iterations, 88% of the 90% credible intervals contained the true R. With `n_sim = 100`, `MH()` and 1,000 iterations, only 78% did, and the true R fell below the posterior too often.

## Filtering an outbreak over time

The fits above use a finished outbreak. To follow one as it unfolds, treat the outbreak as a state-space model: the latent state is the simulated outbreak, the dynamics advance it by one reporting interval, and each day's report is the data. [`outbreak_state_space`](@ref) builds that model for [SSMProblems.jl](https://github.com/TuringLang/SSMProblems.jl). Particle filters written against that interface run on it unchanged. The example below uses the bootstrap filter from [GeneralisedFilters.jl](https://github.com/TuringLang/GeneralisedFilters.jl). Each step continues a copy of the previous state with `simulate(model, state; max_time)`.

!!! note
    EpiBranch does not install SSMProblems; add it with `using Pkg; Pkg.add("SSMProblems")`. Loading it makes `outbreak_state_space` available. The extension works with SSMProblems 0.6 and 0.7.

The outbreak below runs in a population of 500 with infections at rate 0.4 per infectious person per day and recovery at rate 0.2. Each case is reported with probability about one half, so the daily report is Poisson with mean half the new infections of the day, plus 0.1 to allow a report on a day with no new infections. `observe(t, state)` gives the distribution of the report on day `t`, reading the new infections off the state with the [`TransitionCount`](@ref) signal. The data are generated by stepping the dynamics and drawing each report from `observe`. This works the same on SSMProblems 0.6 and 0.7.

```@example inference
using SSMProblems, GeneralisedFilters

make_model(rate) = ModelSpec(
    HomogeneousProcess(transmission_rate = rate, population_size = 500);
    progression = [Transition(:recovered; rate = 0.2, terminal = true)]
)

new_infections = TransitionCount(:infection)
infectious = Prevalence(:infection, :recovered)
observe(t, state) = Poisson(0.5 * new_infections(state, (t - 1.0, Float64(t))) + 0.1)

# the prior starts the outbreak with 5 cases; `dt` is the step length in days
truth = outbreak_state_space(make_model(0.4), observe; n_initial = 5)
function simulate_outbreak(rng, ssm, n_days)
    state = SSMProblems.simulate(rng, SSMProblems.prior(ssm))
    true_infectious = Float64[]
    reports = Int[]
    for t in 1:n_days
        state = SSMProblems.simulate(rng, SSMProblems.dyn(ssm), t, state)
        push!(true_infectious, infectious(state, (t - 1.0, Float64(t))))
        push!(reports, rand(rng, observe(t, state)))
    end
    return true_infectious, reports
end

true_infectious, reports = simulate_outbreak(StableRNG(11), truth, 20)
println("Daily reports: ", reports)
```

`GeneralisedFilters.filter` runs a bootstrap filter with 100 particles over the reports. Each day it advances the simulated outbreaks with the dynamics, weights them by their fit to the report of that day and resamples. It returns the weighted particles after the last report and the log marginal likelihood of the reports. Filtering the first 5, 10, 15 and 20 days gives the weighted mean number of infectious cases on each of those days, which follows the rise in the true number although the filter never sees it. With only 100 particles it runs above the true number late on. More particles narrow that gap.

```@example inference
function filter_outbreak(rng, ssm, reports, n_days; n_particles = 100)
    final, log_evidence = GeneralisedFilters.filter(
        rng, ssm, GeneralisedFilters.BF(n_particles), reports[1:n_days]
    )
    w = GeneralisedFilters.get_weights(final)
    n = [infectious(p.state, (n_days - 1.0, Float64(n_days))) for p in final.particles]
    return sum(w .* n), log_evidence
end

days = 5:5:20
filtered = [filter_outbreak(StableRNG(1), truth, reports, d)[1] for d in days]
println("True infectious: ", true_infectious[days])
println("Filtered mean:   ", round.(filtered; digits = 0))
```

The log marginal likelihood of the reports can be compared across parameter values. The estimate is noisy because it comes from a finite number of particles. Each rate below is therefore filtered three times.

```@example inference
for rate in (0.2, 0.3, 0.4, 0.5, 0.6)
    ssm = outbreak_state_space(make_model(rate), observe; n_initial = 5)
    estimates = [filter_outbreak(StableRNG(s), ssm, reports, 20)[2] for s in 1:3]
    println("rate = $rate: log marginal likelihood ", round.(estimates; digits = 1))
end
```

The likelihood is highest near the true rate of 0.4.

## Gradients of simulated outcomes

A gradient-based sampler needs the slope of what it samples, and a discrete
simulated outcome — whether a contact is infected, how many secondary cases a
draw gives — has none almost everywhere: nudge a parameter and the outcome
stays the same until, at some threshold, it jumps. The Metropolis-Hastings sampler above therefore
takes only a likelihood value, not its slope.
[StochasticAD.jl](https://github.com/gaurav-arya/StochasticAD.jl) gives an
*unbiased estimator* of the derivative of an expectation over a choice like
this, without relaxing the model into something continuous, by tracking
what a draw would have been under a hypothetical change to the parameter
alongside the draw actually taken. Each estimate is noisy; only its average
over many calls should match a reference derivative.

!!! note
    StochasticAD.jl is not installed with EpiBranch; add it with
    `using Pkg; Pkg.add("StochasticAD")`. It is an experimental package,
    checked so far only against the parts of the simulation below, not the whole
    of `simulate`.

The offspring distributions already compose with it, with no change needed in
EpiBranch: `draw_offspring` calls `rand(rng, offspring)` on a plain
Distributions.jl object, and StochasticAD overloads `rand` for `Poisson`
directly and for `NegativeBinomial` (what `NegBin` returns) through its own
Gamma-Poisson mixture. Averaging many single-draw estimates gives the
derivative of the mean offspring count with respect to R:

```@example inference
using StochasticAD

R0, k0 = 2.5, 0.5
rng_sad = StableRNG(1)
negbin_grad = mean(
    StochasticAD.derivative_estimate(R -> rand(rng_sad, NegBin(R, k0)), R0)
        for _ in 1:4000
)
println("d(mean offspring)/dR ≈ $(round(negbin_grad, digits = 2)) (exact: 1.0)")
```

The competing-risk draw, which decides whether host
susceptibility, infector infectiousness or an intervention's leaky effect
blocks a transmission, draws from `Bernoulli(prob)` rather than comparing a
raw uniform against `prob`, so `prob` is already free to be a
`StochasticTriple`. That alone is not enough: the decision that follows the
draw is itself a step function of `prob`, and StochasticAD refuses to branch
on a triple directly. `StochasticAD.propagate` reruns a decision like that on
each alternative the draw represents, instead of comparing against it:

```@example inference
_survives(blocked::Integer) = blocked == 0 ? 1.0 : 0.0
_survives(x::StochasticAD.StochasticTriple) = StochasticAD.propagate(_survives, x)

function contacts_surviving(rng, prob, n)
    return sum(_survives(rand(rng, Bernoulli(prob))) for _ in 1:n)
end

p0, n_contacts = 0.3, 2000
rng_block = StableRNG(1)
block_grad = mean(
    StochasticAD.derivative_estimate(p -> contacts_surviving(rng_block, p, n_contacts), p0)
        for _ in 1:300
)
println("d(# surviving)/dp ≈ $(round(block_grad, digits = 1)) (exact: $(-n_contacts))")
```

### Under interventions

The same question for an intervention is how the expected outcome moves with the intervention's own parameters: the vaccine's efficacy, the delay before isolation, the share of contacts traced. [`score_function_gradient`](@ref) estimates the gradient by simulating, and weighting each run's outcome by the gradient of the log-likelihood of its infection record. It needs `ForwardDiff` loaded and a network or household model whose interventions declare [`infection_likelihood_compatible`](@ref). `StochasticAD.derivative_estimate` does not run through `simulate` yet, so the estimates here come from the score function where it applies and otherwise from a finite difference of the mean outcome. The finite difference reuses the seeds at both ends of the step, so the runs share their random numbers and the difference is not swamped by simulation noise.

The model is a 200-person small-world network with isolation after a delay with mean `θ[1]` days and a vaccine of efficacy `θ[2]` that reaches 60% of people before the outbreak. The outcomes are the final size and the probability that an outbreak from one case stays below 20 cases.

```@example inference
using Graphs, ForwardDiff, Random

clinical = clinical_presentation(incubation_period = LogNormal(1.0, 0.3),
    prob_asymptomatic = 0.0)
ws = watts_strogatz(200, 6, 0.1; rng = StableRNG(1))
build(θ) = ModelSpec(NetworkProcess(ws, Exponential(16.0));
    progression = [Transition(:recovered; from = :infection, delay = 7.0, terminal = true)],
    interventions = [
        Isolation(delay = Exponential(θ[1]), test_sensitivity = 1.0, duration = 7.0),
        MassVaccination(efficacy = θ[2], coverage = 0.6, eligibility_time = -10.0)],
    attributes = clinical)

final_size(state) = state.cumulative_cases
contained(state) = state.cumulative_cases < 20 ? 1.0 : 0.0

# Central difference in parameter j of the mean outcome; run i uses the seed
# `seed + i` at both ends of the step
function fd_gradient(build, θ, outcome, j, h; n_runs, seed = 1, kwargs...)
    mean_at(t) = mean(
        outcome(simulate(build(t); rng = Xoshiro(seed + i), kwargs...)) for i in 1:n_runs
    )
    up, down = copy(θ), copy(θ)
    up[j] += h
    down[j] -= h
    return (mean_at(up) - mean_at(down)) / 2h
end

θ = [2.0, 0.5]
for (name, outcome) in (("final size", final_size), ("containment", contained))
    sf = score_function_gradient(build, θ, outcome; n_runs = 2000, n_initial = 1)
    fd = fd_gradient(build, θ, outcome, 2, 0.1; n_runs = 2000, n_initial = 1)
    println("d($name)/d(efficacy): score function ", round(sf.gradient[2], digits = 2),
        " ± ", round(sf.stderr[2], digits = 2), ", finite difference ", round(fd, digits = 2))
end
```

More effective vaccine means smaller outbreaks and more of them contained, and the two estimators agree within the score function's standard error.

The delay before isolation is not in the score function's reach. The infection record holds the times people were removed, not the delay that produced them, so the log-likelihood does not depend on the delay and its score-function gradient is zero whatever the true slope. Only the finite difference sees it:

```@example inference
for (name, outcome) in (("final size", final_size), ("containment", contained))
    sf = score_function_gradient(build, θ, outcome; n_runs = 2000, n_initial = 1)
    fd = fd_gradient(build, θ, outcome, 1, 0.5; n_runs = 2000, n_initial = 1)
    println("d($name)/d(isolation delay): score function ", sf.gradient[1],
        ", finite difference ", round(fd, digits = 3))
end
```

A longer delay gives larger outbreaks and less containment, which the finite difference shows and the score function misses.

On a [`RoutedNetwork`](@ref) the score function does not apply, and contact tracing is the other intervention the likelihood cannot stand in for, so the finite difference is the only check. Here household contacts go on transmitting when a case isolates and community contacts do not, and `θ[2]` is the probability that each of a case's contacts is traced and quarantined. Both outcomes come from one pass over the seeds:

```@example inference
nbrs(g) = [collect(neighbors(g, i)) for i in 1:nv(g)]
hh_adj = nbrs(watts_strogatz(150, 4, 0.1; rng = StableRNG(99)))
comm_adj = nbrs(watts_strogatz(150, 4, 0.5; rng = StableRNG(98)))

build_routed(θ) = ModelSpec(
    RoutedNetwork([
        RouteWindow(:household; until = (:recovered,), removed_by_interventions = false,
            kernel = Weibull(1.5, 25.0), reach = hh_adj),
        RouteWindow(:community; until = (:recovered,), removed_by_interventions = true,
            kernel = Exponential(25.0), reach = comm_adj)]);
    progression = [Transition(:recovered; from = :infection, delay = 10.0, terminal = true)],
    interventions = [
        Isolation(delay = Exponential(θ[1]), test_sensitivity = 1.0, duration = Inf),
        ContactTracing(probability = θ[2], delay = Exponential(1.0),
            action = Quarantine(duration = Inf))],
    attributes = clinical_presentation(incubation_period = LogNormal(0.5, 0.3),
        prob_asymptomatic = 0.0))

# size and containment (fewer than 30 cases) in one pass
both(state) = [state.cumulative_cases, state.cumulative_cases < 30 ? 1.0 : 0.0]

for (j, name, h) in ((1, "isolation delay", 0.5), (2, "tracing coverage", 0.1))
    g = fd_gradient(build_routed, θ, both, j, h; n_runs = 1000, n_initial = 3)
    println("d/d($name): final size ", round(g[1], digits = 2),
        ", containment ", round(g[2], digits = 3))
end
```

Faster isolation and more tracing both shrink the outbreak and raise the chance of containing it. Each estimate carries Monte Carlo error from the finite number of runs, which the shared seeds reduce but do not remove: compare a step's estimate with a second set of seeds before relying on it.

A gradient with respect to tracing coverage or isolation delay through the simulation itself, with ForwardDiff or StochasticAD, is not available: `simulate` on a `RoutedNetwork` with isolation and tracing stops with a `MethodError` when the delay or the tracing probability is a ForwardDiff dual number, so the finite difference above is the tool for these parameters until that changes. For a gradient-based sampler, use the likelihood functions with Enzyme or Mooncake.

## Clusters started by more than one case

Some clusters start from more than one introduced case: for example, two
travellers arriving together. Passing `seeds`, the number of index cases in
each cluster, to `chain_size_distribution` accounts for this (or to
[`ChainSizes`](@ref) when you call `loglikelihood` directly). All clusters are
assumed to have finished, and the exact formula still applies.

```@example inference
true_R, true_k = 0.6, 0.2

rng = StableRNG(7)
n = 50
seeds = rand(rng, [1, 1, 1, 2], n)  # a quarter of clusters start from two cases
size_per_index_case = chain_size_distribution(NegBin(true_R, true_k))
# each cluster's size is the sum of the chains started by each of its index cases
sizes = [sum(rand(rng, size_per_index_case) for _ in 1:s) for s in seeds]

println("Clusters: $(length(sizes)) (one / two index cases: " *
        "$(count(==(1), seeds)) / $(count(==(2), seeds)))")

@model function cluster_size_model(sizes, seeds)
    R ~ LogNormal(0.0, 1.0)
    k ~ LogNormal(-1.0, 1.0)
    sizes ~ chain_size_distribution(BranchingProcess(NegBin(R, k)); seeds = seeds)
end

posterior = sample(StableRNG(14), cluster_size_model(sizes, seeds), NUTS(), 1000; progress = false)
println("True R=$true_R, k=$true_k")
summarise_posterior(posterior, :R)
summarise_posterior(posterior, :k)
```

With 50 clusters the credible interval for k is wide; chain sizes hold less
information about superspreading than offspring counts do.

## Watching long fits

For fits that take a long time, `sample` accepts a `callback` function that
runs after every step, which you can use to log progress, for example with
[TensorBoardLogger.jl](https://github.com/JuliaLogging/TensorBoardLogger.jl).
