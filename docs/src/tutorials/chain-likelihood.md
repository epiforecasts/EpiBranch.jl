# Likelihood of chain data


To ask how well a value of R explains observed chain sizes, put the sizes in
[`ChainSizes`](@ref) and compute the log-likelihood with `loglikelihood`. The
higher the log-likelihood, the better that value of R explains the data. The
calculation assumes each chain started from one index case and has finished
growing; see the [inference tutorial](inference.md) for clusters that started
from several cases or may still be growing.

```@example chain_likelihood
using EpiBranch
using Distributions
nothing # hide
```

```@example chain_likelihood
data = ChainSizes([1, 1, 2, 1, 3, 1, 1, 5, 1, 2])

# Compare values of R for Poisson offspring
for R in [0.3, 0.5, 0.7, 0.9]
    ll = loglikelihood(data, Poisson(R))
    println("Poisson(R = $R): log-likelihood = $(round(ll, digits=2))")
end
```

Of the values tried, the log-likelihood is highest for R between 0.3 and 0.7;
[Estimating R and k from counts and chain sizes](inference.md) finds the maximum.

With negative binomial offspring:

```@example chain_likelihood
ll = loglikelihood(data, NegBin(0.9, 0.5))
println("NegBin(R = 0.9, k = 0.5): log-likelihood = $(round(ll, digits=2))")
```

## Under-reporting

If only some cases are detected, observed clusters are smaller than the true
ones, and a lone detected case may belong to a larger cluster. To allow for
this, say that each case is reported independently with probability
`probability`, using a [`Reporting`](@ref) step in the model's `progression`.
This model has no symptom onset to report from, so `from` names the infection
time instead. Each observed cluster size is then the number of reported cases
out of its true size.

```@example chain_likelihood
data = ChainSizes([1, 1, 2, 1, 3, 1, 1, 5, 1, 2])
full = ModelSpec(BranchingProcess(Poisson(0.9)))
partial = ModelSpec(BranchingProcess(Poisson(0.9));
    progression = [
        Reporting(delay = 0.0, probability = 0.7, from = ind -> ind.infection_time),
    ])
println("All cases detected: $(round(loglikelihood(data, full), digits=2))")
println("70% detected:       $(round(loglikelihood(data, partial), digits=2))")
```

The log-likelihood changes because the model of what was observed changes.
Fit R under the reporting you believe applies: assuming complete reporting
when some cases are missed makes clusters look smaller than they are, and
biases the estimate of R downwards.

!!! note "What an observed cluster is"
    The likelihood treats each observed cluster as all the reported cases of one true chain. It assumes that an unreported case in the middle of a chain does not split it into two observed clusters. Cluster data from contact tracing can violate this assumption when a link runs through an undetected case. With `MinimumSize` and `R > 1`, the event "the chain reached at least `min_size`" also includes chains that never end.

!!! note "Clusters with no detected case"
    A cluster with no detected case does not appear in the data. The likelihood conditions on at least one case being detected, which avoids biasing a joint fit of R and `probability` towards high reporting.

## Offspring counts

If you know who infected whom, put the number of secondary cases each case
caused in [`OffspringCounts`](@ref):

```@example chain_likelihood
offspring_data = OffspringCounts([0, 1, 2, 0, 3, 1, 0, 2, 5, 0])
ll = loglikelihood(offspring_data, Poisson(1.4))
println("Offspring counts, Poisson(R = 1.4): log-likelihood = $(round(ll, digits=2))")
```

## Chain lengths

If you know how many generations each chain lasted rather than how many cases
it had, put these in [`ChainLengths`](@ref), with 0 for a chain where the index
case infected nobody:

```@example chain_likelihood
length_data = ChainLengths([0, 1, 0, 2, 1, 0, 0, 3, 0, 1])
ll = loglikelihood(length_data, Poisson(0.5))
println("Chain lengths, Poisson(R = 0.5): log-likelihood = $(round(ll, digits=2))")
```

## Building from contact-tracing records

Contact-tracing data usually come as a table of infector-infectee pairs or a
table of cluster memberships, not as counts already tallied.
[`OffspringCounts`](@ref) and [`ChainSizes`](@ref) build directly from those
records. For pairs, give the infector IDs and the infectee IDs as two vectors
of the same length; `unlinked` is the number of further cases with no known
infector and no known secondary cases. For clusters, give each case's cluster
label:

```@example chain_likelihood
# 1 infected 2; 2 infected 3 and 4; two further cases have no known links.
infector = [1, 2, 2]
infectee = [2, 3, 4]
offspring_from_pairs = OffspringCounts(infector, infectee; unlinked = 2)

# Chain 1 has 2 cases, chain 2 has 1, chain 3 has 3.
sizes_from_membership = ChainSizes(; membership = [1, 1, 2, 3, 3, 3])
println(sort(offspring_from_pairs.data))
println(sort(sizes_from_membership.data))
```

The first line lists the number of secondary cases for each of the six cases;
the second lists the three chain sizes.

## Size classes

Published cluster data are often tabulated in size classes, such as "1", "2 to 5" and "6 or more", rather than as exact sizes. [`ChainSizeClasses`](@ref) takes the lower and upper bound of each class, with `Inf` as the upper bound of an open-ended class, and the number of chains in each. The likelihood is that of the classes themselves, the sum over classes of the count times the log-probability of a size in that class.

```@example chain_likelihood
classes = ChainSizeClasses([1, 2, 6], [1, 5, Inf], [60, 30, 10])
for R in [0.5, 0.7, 0.9]
    ll = loglikelihood(classes, NegBin(R, 0.5))
    println("NegBin(R = $R, k = 0.5): log-likelihood = $(round(ll, digits=2))")
end
```

## A different offspring distribution for the index case

If the index case transmits differently from later cases, for example because it was imported and arrived part-way through its infectious period, use [`IndexChainSize`](@ref). It takes the offspring distribution of the index case and that of every later case, and works as a chain-size law with `loglikelihood`.

```@example chain_likelihood
index_law = IndexChainSize(Poisson(0.3), NegBin(0.8, 0.5))
println("P(size = 1): $(round(pdf(index_law, 1), digits=3)), mean size: $(round(mean(index_law), digits=2))")
sizes = ChainSizes([1, 2, 5, 1])
println("Index case as the rest: $(round(loglikelihood(sizes, NegBin(0.8, 0.5)), digits=2))")
println("Index case Poisson(0.3): $(round(loglikelihood(sizes, index_law), digits=2))")
```

## Chains that may go unrecorded

When clusters are found by investigation rather than case by case, a whole chain is either recorded or missed, and larger chains are more likely to be noticed. [`ChainDetection`](@ref) describes this: `ChainDetection(q)` records a chain of `n` cases with probability `1 - (1 - q)^n`, and a function of chain size can be passed instead. Used as the model's `observation`, it turns the chain-size distribution into a [`DetectedChainSize`](@ref), which is the exact distribution reweighted by the recording probability and renormalised, so unrecorded chains are allowed for.

```@example chain_likelihood
detected_model = ModelSpec(BranchingProcess(NegBin(0.8, 0.5));
    observation = ChainDetection(0.3))
detected = chain_size_distribution(detected_model)
exact = chain_size_distribution(NegBin(0.8, 0.5))
println("P(size = 1), all chains recorded: $(round(pdf(exact, 1), digits=3))")
println("P(size = 1), chains recorded with probability 1 - 0.7^n: $(round(pdf(detected, 1), digits=3))")
println("Log-likelihood of the sizes above: $(round(loglikelihood(data, detected_model), digits=2))")
```

Single cases are the chains most likely to be missed, so among recorded chains they are rarer than the exact distribution says.
