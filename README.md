
# Branching process models for infectious disease epidemiology <img src="docs/src/assets/logo-dark.svg" align="right" height="139" alt="EpiBranch.jl logo" />

<!-- badges: start -->
[![CI](https://github.com/epiforecasts/EpiBranch.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/epiforecasts/EpiBranch.jl/actions/workflows/CI.yml)
[![docs stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://epiforecasts.github.io/EpiBranch.jl/stable/)
[![docs dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://epiforecasts.github.io/EpiBranch.jl/dev/)
[![codecov](https://codecov.io/gh/epiforecasts/EpiBranch.jl/graph/badge.svg)](https://codecov.io/gh/epiforecasts/EpiBranch.jl)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl)
<!-- badges: end -->

[EpiBranch.jl](https://github.com/epiforecasts/EpiBranch.jl) is a Julia package for branching-process and related models in epidemiology. It does both stochastic simulation and analytical inference, and uses closed-form results where they exist. A flexible extension interface includes interventions, host attributes and transmission over contact networks.

It started as a unification of five R packages ([ringbp](https://github.com/epiforecasts/ringbp), [simulist](https://github.com/epiverse-trace/simulist), [epichains](https://github.com/epiverse-trace/epichains), [superspreading](https://github.com/epiverse-trace/superspreading) and [pepbp](https://github.com/sophiemeakin/pepbp)) but adds type-structured offspring and a single interface across simulation and analytical methods.

## Installation

Install it from the General registry with `Pkg.add("EpiBranch")`. See the [installation guide](docs/src/installation.md) for more.

## Quick start

```julia
using EpiBranch
using Distributions

iso = Isolation(delay = Exponential(2.0), duration = 7.0)
ct = ContactTracing(
    probability = 0.5, delay = Exponential(1.5),
    action = Quarantine(duration = 7.0)
)

# A ModelSpec ties a transmission process together with the population it
# acts on (attributes) and the policy in force (interventions), so that
# simulate and loglikelihood account for all three.
model = ModelSpec(
    BranchingProcess(NegBin(2.5, 0.16), LogNormal(1.6, 0.5));
    interventions = [iso, ct],
    attributes = clinical_presentation(incubation_period = LogNormal(1.5, 0.5)),
)

results = simulate(model, 500; max_cases = 5000)

containment_probability(results).proportion
```

## Unified model

EpiBranch.jl unifies a set of R packages that share the same underlying branching-process model. ringbp, epichains, superspreading, simulist, and pepbp each re-implement that model — offspring distribution, generation time, often interventions — for whichever analysis they're built around. EpiBranch.jl has one model that all the analyses run on.

On top of that, the unification gives you:

- One `loglikelihood` call that works for offspring counts, chain sizes, or chain lengths, picking the right method for whichever shape of data you give it.
- Interventions you can stack in any combination (isolation, contact tracing, ring vaccination, time-varying policies), interacting correctly through competing risks on individual cases.
- A model that works directly with [Turing.jl](https://turinglang.org) for Bayesian inference over R, k, and any other parameters, including under whatever interventions you have added.

### Performance

Benchmark scripts comparing EpiBranch.jl against R equivalents (epichains, ringbp) are in [`benchmarks/`](benchmarks/). See the [benchmarks page](https://epiforecasts.github.io/EpiBranch.jl/stable/benchmarks) in the documentation for details.

## Documentation

For information on how to use the package, see the [documentation](https://epiforecasts.github.io/EpiBranch.jl/).
