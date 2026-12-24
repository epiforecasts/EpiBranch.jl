# Covariates, truncation and several index cases

These extensions build on [Estimating R and k from counts and chain sizes](inference.md): offspring counts whose R depends on case-level covariates, counts that only include cases who infected someone, and clusters started by more than one case.

```@example offspring-extensions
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
```

## Case-level covariates

The number of secondary cases a case causes often depends on its own
characteristics: the setting of exposure, age, or time of infection. The data
below have one binary covariate `x` (household or community exposure), and
each case's R depends on it through a log link,
log(R) = β0 + β1 × x. The dot in `exp.(...)`, `.+` and `.*` applies the
operation to every element, as R's vectorised arithmetic does.

```@example offspring-extensions
rng_cov = StableRNG(7)
x = rand(rng_cov, 0:1, 100)  # household (1) or community (0) exposure
β0_true, β1_true, k_true = -0.3, 0.8, 0.6
R_true = exp.(β0_true .+ β1_true .* x)  # each case's R
y = [rand(rng_cov, NegBin(R, k_true)) for R in R_true]  # one count per case
```

Passing a vector of offspring distributions, one per case, evaluates each count
against its own distribution:

```@example offspring-extensions
ll = loglikelihood(OffspringCounts(y), NegBin.(R_true, k_true))
println("Log-likelihood at the true values: $(round(ll, digits = 2))")
```

To fit β0, β1 and k, combine the per-case distributions with
`product_distribution` (from Distributions.jl) so that one `~` line covers all
the counts:

```@example offspring-extensions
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

## Data that only include cases who infected someone

Some contact-tracing data list only cases with at least one secondary case.
Fitting these as if they were all cases would overestimate R. Truncate each
offspring distribution at 1 so that the likelihood allows for the missing
zeros:

```@example offspring-extensions
spreaders = y .> 0  # cases with at least one secondary case
truncated_offspring = truncated.(NegBin.(R_true[spreaders], k_true), 1, Inf)
ll = loglikelihood(OffspringCounts(y[spreaders]), truncated_offspring)
println("Log-likelihood of the spreaders only: $(round(ll, digits = 2))")
```

## Clusters started by more than one case

Some clusters start from more than one introduced case: for example, two
travellers arriving together. Passing `seeds`, the number of index cases in
each cluster, to `chain_size_distribution` accounts for this (or to
[`ChainSizes`](@ref) when you call `loglikelihood` directly). All clusters are
assumed to have finished, and the exact formula still applies.

```@example offspring-extensions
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
