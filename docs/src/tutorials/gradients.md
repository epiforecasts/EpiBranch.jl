# Gradients

A gradient-based sampler needs the slope of its target. Discrete simulated
outcomes, such as whether a contact is infected or how many secondary cases a
draw gives, have no slope almost everywhere: nudge a parameter and the outcome
stays the same until, at some threshold, it jumps. The Metropolis-Hastings sampler in [Fitting under interventions](fitting-interventions.md) therefore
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

StochasticAD overloads `rand` for `Poisson`, `Bernoulli`, `Binomial`, `Geometric` and `Categorical` distributions with a stochastic triple as parameter. A negative binomial offspring count is therefore written as its Gamma-Poisson mixture: a gamma-distributed rate that does not depend on the parameter, then a Poisson draw with mean `R` times that rate. Averaging many single-draw estimates gives the derivative of the mean offspring count with respect to R:

```@example gradients
using Distributions
using StableRNGs
using Statistics
using StochasticAD

function negbin_offspring(rng, R, k)
    rate = rand(rng, Gamma(k, 1 / k))
    return rand(rng, Poisson(R * rate))
end

R0, k0 = 2.5, 0.5
rng_sad = StableRNG(1)
negbin_grad = mean(
    StochasticAD.derivative_estimate(R -> negbin_offspring(rng_sad, R, k0), R0)
        for _ in 1:4000
)
println("d(mean offspring)/dR ≈ $(round(negbin_grad, digits = 2)) (exact: 1.0)")
```

The competing-risk draw decides whether host susceptibility, infector infectiousness or the leaky effect of an intervention blocks a transmission. It draws from `Bernoulli(prob)` instead of comparing a raw uniform against `prob`, so `prob` can be a `StochasticTriple`. That is not enough on its own, because StochasticAD refuses to branch on a triple and a decision such as `blocked == 0 ? 1.0 : 0.0` raises an error. The decision has to be written as arithmetic on the draw, here `1 - blocked`:

```@example gradients
function contacts_surviving(rng, prob, n)
    return sum(1 - rand(rng, Bernoulli(prob)) for _ in 1:n)
end

p0, n_contacts = 0.3, 2000
rng_block = StableRNG(1)
block_grad = mean(
    StochasticAD.derivative_estimate(p -> contacts_surviving(rng_block, p, n_contacts), p0)
        for _ in 1:300
)
println("d(# surviving)/dp ≈ $(round(block_grad, digits = 1)) (exact: $(-n_contacts))")
```

This section does not cover gradients of simulated outputs under interventions.
For a gradient-based sampler, use the likelihood functions with Enzyme or
Mooncake.
