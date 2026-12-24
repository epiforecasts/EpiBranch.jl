# Custom offspring distributions

A function in place of the offspring distribution ([Change how many people each case infects](@ref)) is enough for simulation. For the closed-form results as well (the extinction probability, the chain-size distribution and the likelihood of chain sizes), the offspring law has to be a distribution or an offspring specification. This page covers both. It assumes [Extending EpiBranch](extending.md).

## Combining existing distributions

Often an existing distribution will do. Distributions.jl combines distributions with `MixtureModel`, `truncated` and others, and [`BranchingProcess`](@ref) accepts the result. Here 40% of cases infect nobody and the rest follow a negative binomial (mean 3, dispersion 0.5); `NegativeBinomial(r, p)` is Distributions.jl's own parameterisation:

```@example offspring
using EpiBranch
using Distributions
using StableRNGs
using Random: AbstractRNG

zero_inflated = MixtureModel([Dirac(0), NegativeBinomial(0.5, 0.5 / (0.5 + 3.0))], [0.4, 0.6])
mixture_runs = simulate(BranchingProcess(zero_inflated, Exponential(5.0)), 200;
    max_cases = 200, rng = StableRNG(1))
(mean_R = mean(zero_inflated), contained = containment_probability(mixture_runs).proportion)
```

The mean R is 0.6 × 3 = 1.8. A mixture like this works for simulation, but has no closed-form chain-size distribution.

## A distribution of your own

A distribution with no standard family subtypes the matching `UnivariateDistribution` and defines `rand`, `logpdf`, `minimum`, `maximum` and `insupport`. This one gives a batch of cases with probability `p` and none otherwise:

```@example offspring
struct FixedBatch{T <: Real} <: DiscreteUnivariateDistribution
    p::T
    size::Int
end
Distributions.minimum(::FixedBatch) = 0
Distributions.maximum(d::FixedBatch) = d.size
Distributions.insupport(d::FixedBatch, n::Integer) = n == 0 || n == d.size
function Distributions.logpdf(d::FixedBatch, n::Int)
    return n == d.size ? log(d.p) : n == 0 ? log1p(-d.p) : -Inf
end
Distributions.mean(d::FixedBatch) = d.p * d.size
Base.rand(rng::AbstractRNG, d::FixedBatch) = rand(rng) < d.p ? d.size : 0

batch = FixedBatch(0.4, 3)
runs = simulate(BranchingProcess(batch, Exponential(5.0)), 200; max_cases = 200, rng = StableRNG(1))
containment_probability(runs).proportion
```

The simulation calls `rand(rng, offspring)`, so a `rand` method is all it needs. The closed-form results have fallbacks for any discrete distribution, built from `logpdf` and `mean`:

```@example offspring
(extinction = extinction_probability(batch),
 chain_size_1 = pdf(chain_size_distribution(batch), 1),
 loglik = loglikelihood(ChainSizes([1, 1, 4, 1, 7]), batch))
```

A distribution with a known closed-form chain-size law, such as a Poisson (Borel) or negative binomial, can skip the fallback by defining a method of `chain_size_distribution` for its type that returns that law.

## Offspring specifications

An offspring specification replaces what `BranchingProcess` draws for each case with something that is not a single distribution. [`ClusterMixed`](@ref)`(build, mixing)` is the built-in one: the offspring parameters vary from chain to chain, as when R differs between clusters. A specification needs:

| For | Define | Required |
|---|---|---|
| Simulation | `EpiBranch.draw_offspring(rng, offspring, individual, state)`, returning the number of secondary cases | yes |
| Closed-form chain sizes | [`chain_size_distribution`](@ref)`(offspring)`, returning the chain-size distribution; without it the likelihood falls back to simulation | no |
| The threshold | [`reproduction_number`](@ref)`(offspring)` | no |
| Extinction | [`extinction_probability`](@ref)`(offspring)` | no |
| Use without a generation time | a one-argument `BranchingProcess` constructor wrapping the type in an [`Infectiousness`](@ref) window | no |

`BranchingProcess(offspring, generation_time)` already accepts any type. The method reads the case's own record, so a specification can depend on the case. Here the index case of each chain has a different offspring distribution from the cases it infects, and the closed-form chain size is the built-in [`IndexChainSize`](@ref):

```@example offspring
struct IndexBoost{I, L}
    index::I
    later::L
end

function EpiBranch.draw_offspring(rng, o::IndexBoost, individual, state)
    return rand(rng, individual.parent_id == 0 ? o.index : o.later)
end
EpiBranch.reproduction_number(o::IndexBoost) = mean(o.later)
EpiBranch.chain_size_distribution(o::IndexBoost) = IndexChainSize(o.index, o.later)

spec = IndexBoost(Poisson(4.0), Poisson(0.7))
model = BranchingProcess(spec, Exponential(5.0))
sizes = [r.cumulative_cases for r in simulate(model, 2000; max_cases = 500, rng = StableRNG(1))]
(simulated = mean(sizes .== 1), closed_form = pdf(chain_size_distribution(spec), 1),
 R = reproduction_number(model))
```

[`ClusterMixed`](@ref) stores each chain's parameters on its index case and passes them down to every case in the chain through `parent_id`.
