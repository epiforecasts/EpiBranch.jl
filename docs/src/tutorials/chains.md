# Chain statistics

How large do transmission chains get? A transmission chain (or cluster) is the set of cases that descend from one index case. This page computes chain sizes and lengths from simulations and gives their exact distributions. To evaluate the likelihood of observed chain sizes and fit R to them, see [Likelihood of chain data](chain-likelihood.md) and [Estimating R and k from counts and chain sizes](inference.md).

## Chain statistics

The model below has Poisson offspring with R = 0.9 (each case causes on average
0.9 secondary cases) and an exponential generation time with a mean of 5 days.
The simulation starts from 20 index cases and stops if it reaches 10,000 cases
(`10_000` is Julia's way of writing 10000 readably).

```@example chains
using EpiBranch
using Distributions
using DataFrames
using StableRNGs

model = BranchingProcess(Poisson(0.9), Exponential(5.0))

rng = StableRNG(42)  # a fixed seed makes the results reproducible
state = simulate(model; n_initial = 20, max_cases = 10_000, rng = rng)

cs = chain_statistics(state)
first(cs, 10)
```

Each row is one chain. `size` is the number of cases in the chain, including
the index case. `length` is the number of generations of onward transmission.
An index case that infects nobody has size 1 and length 0 (the R package
epichains counts this as length 1).

```@example chains
println("Mean size: $(round(mean(cs.size), digits=2)), Max: $(maximum(cs.size))")
println("Mean length: $(round(mean(cs.length), digits=2))")
```

With R below 1 every chain dies out. Most stay small, but a few grow much
larger than the mean.

## Exact chain size distributions

When R < 1 the distribution of final chain sizes is known exactly for Poisson
offspring (the Borel distribution) and for negative binomial offspring (the
gamma-Borel distribution). `NegBin(R, k)` is a negative binomial with mean R and
dispersion k; smaller k means more superspreading.

```@example chains
# Poisson offspring with R = 0.8: Borel chain sizes
d_borel = chain_size_distribution(Poisson(0.8))
println("Poisson(R = 0.8), mean chain size: $(round(mean(d_borel), digits=2))")

# Negative binomial offspring with R = 0.8, k = 0.5
d_nb = chain_size_distribution(NegBin(0.8, 0.5))
println("NegBin(R = 0.8, k = 0.5), P(size = 1): $(round(pdf(d_nb, 1), digits=4))")
```

With a Makie backend loaded, [`chain_size_plot`](@ref) checks simulated chain sizes against the exact law.

```@example chains
using CairoMakie

sizes = chain_statistics(simulate(BranchingProcess(Poisson(0.8)), 5_000;
    rng = StableRNG(1))).size
chain_size_plot(sizes, d_borel; max_size = 20)
```

The mean chain size with R = 0.8 is 1/(1 − R) = 5. P(size = 1) is the
probability that an introduction causes no onward transmission at all; with
strong superspreading (k = 0.5) most introductions do not spread.
