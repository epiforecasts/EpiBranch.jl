# Observation models

An observation model describes how cases come to be observed. The built-in ones, [`MinimumSize`](@ref) and [`TruncatedChainSize`](@ref), cover a lower limit on cluster size. This page writes one of your own. It assumes [Extending EpiBranch](extending.md).

An observation model is a type subtyping `ObservationModel` with up to two methods:

1. [`observe`](@ref)`(base_distribution, ::YourObservation)`, for closed-form results: return the distribution of observed chain sizes, given the distribution of true chain sizes. This is often a small new `DiscreteUnivariateDistribution`.
2. `apply_observation!(::YourObservation, state, rng)`, for simulation: mark the observed cases on a finished simulation, by setting `:reported` on each case. Every simulation calls it, and the simulation-based chain-size likelihood counts only the cases it marks (`chain_statistics` still reports every infected case).

Here chains larger than a cap are never observed, so the observed sizes follow the true chain-size distribution truncated at the cap and renormalised. This is truncation (chains above the cap are absent from the data), not censoring (where they would be recorded as "at least the cap").

```@example observation
using EpiBranch
using Distributions

struct TruncatedAtSize <: ObservationModel
    cap::Int
end

struct CappedChainSize{D} <: DiscreteUnivariateDistribution
    base::D
    cap::Int
end
Distributions.minimum(::CappedChainSize) = 1
Distributions.maximum(d::CappedChainSize) = d.cap
Distributions.insupport(d::CappedChainSize, n::Integer) = 1 <= n <= d.cap

function Distributions.logpdf(d::CappedChainSize, n::Integer)
    1 <= n <= d.cap || return -Inf
    Z = sum(pdf(d.base, m) for m in 1:d.cap)
    return logpdf(d.base, n) - log(Z)
end

EpiBranch.observe(base, o::TruncatedAtSize) = CappedChainSize(base, o.cap)
# A simulated case is observed if its whole chain is no larger than the cap.
function EpiBranch.apply_observation!(o::TruncatedAtSize, state, rng)
    cases = filter(is_infected, individuals(state))
    chain_size = Dict{Int, Int}()
    for case in cases
        chain_size[case.chain_id] = get(chain_size, case.chain_id, 0) + 1
    end
    for case in cases
        case.state[:reported] = chain_size[case.chain_id] <= o.cap
    end
    return state
end

sizes = ChainSizes([1, 2, 3, 1, 5])
process = BranchingProcess(NegBin(0.8, 0.5))
(all_observed = loglikelihood(sizes, process),
 truncated_at_10 = loglikelihood(sizes, ModelSpec(process; observation = TruncatedAtSize(10))))
```

Allowing for truncation raises the log-likelihood of these small chains, because chains above 10 cases could never have appeared in the data. No `loglikelihood` method is needed for the observation: `observe` returns a distribution and the package evaluates `logpdf` on it.

## Using it with a model

An observation model is added to any transmission model with a `ModelSpec`, like the other parts, and the model stores and defines nothing for it:

```julia
simulate(ModelSpec(MyModel(...); observation = MinimumSize(2)))
```

The observation is applied after the simulation, and `loglikelihood(data, spec)` reads it from the `ModelSpec`, as for `BranchingProcess`. A model with its own `simulate_once` is the exception: it calls `EpiBranch.apply_observation!(observation, state, rng)` itself at the end of the run, as [`MixingProcess`](@ref) does.

To check a new observation distribution against simulation, see [Checking simulation against the closed form](@ref "Checking simulation against the closed form").
