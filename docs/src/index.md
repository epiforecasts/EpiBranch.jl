# EpiBranch.jl

**EpiBranch.jl** is a [Julia](https://julialang.org/) package for asking how an outbreak grows from a few introduced cases, and what isolation, contact tracing or vaccination would do to it. It simulates outbreaks as branching processes, calculates exact results where they exist (extinction probability, chain-size distributions, the share of transmission caused by the most infectious cases), and fits the same models to outbreak data.

## Quick start

This estimates how often isolation and contact tracing contain an outbreak of a pathogen with R = 2.5 and strong superspreading (k = 0.16). Times are in days.

```@example quickstart
using EpiBranch
using Distributions
using StableRNGs

# Symptomatic cases isolate on average 2 days after onset, for 7 days
iso = Isolation(delay = Exponential(2.0), duration = 7.0)
# Each contact of an isolated case is traced with probability 0.5, on average
# 1.5 days after the case isolates, and quarantined for 7 days
ct = ContactTracing(
    probability = 0.5, delay = Exponential(1.5),
    action = Quarantine(duration = 7.0)
)

# R = 2.5, dispersion k = 0.16. Generation time LogNormal with mean 1.6 and
# sd 0.5 on the log scale (a mean of about 5.6 days); incubation period
# LogNormal(1.5, 0.5) (a mean of about 5.1 days).
model = ModelSpec(BranchingProcess(NegBin(2.5, 0.16), LogNormal(1.6, 0.5));
    interventions = [iso, ct],
    attributes = clinical_presentation(incubation_period = LogNormal(1.5, 0.5)),
)

rng = StableRNG(42)  # a fixed random seed, like set.seed() in R
results = simulate(model, 500; max_cases = 5000, rng = rng)

containment_probability(results).proportion
```

This simulates 500 outbreaks, each starting from one index case and stopped once it reaches 5000 cases. The containment probability is the proportion in which transmission stopped before that cap. With a Makie backend loaded, [`epicurve`](@ref) plots the weekly cases of all 500 runs:

```@example quickstart
using CairoMakie

epicurve(results)
```

The [Getting started](tutorials/getting-started.md) tutorial goes through each step. [How it works](how-it-works.md) shows what the model does for each case and what its parts are. If Julia syntax is new, see [Julia for R users](julia-for-r-users.md).

## Where to find things

- **Learn the package:** [Installation](installation.md), [Julia for R users](julia-for-r-users.md) and the [Getting started](tutorials/getting-started.md) tutorial.
- **Control measures:** [isolation and contact tracing](tutorials/interventions.md), [vaccination](tutorials/vaccination.md) and [budgets and schedules](tutorials/intervention-support.md).
- **Other transmission models:** [multi-type](tutorials/multi-type.md), [network](tutorials/networks.md) and [household](tutorials/households.md) models.
- **Outputs:** [line lists and contact tables](tutorials/linelist.md), [chain statistics](tutorials/chains.md) and [exact results](tutorials/analytical.md).
- **Fitting to data:** [choosing an inference method](tutorials/inference-overview.md).
- **Adding your own pieces:** [Extending EpiBranch](tutorials/extending.md).
- **Reference:** the [Glossary](glossary.md), [Design](design.md), [API reference](api.md) and [Coming from R packages](from-r-packages.md).

## Origins

EpiBranch brings together what five R packages do:

- [ringbp](https://github.com/epiforecasts/ringbp): whether isolation and contact tracing contain an outbreak;
- [simulist](https://github.com/epiverse-trace/simulist): simulated line lists and contact tracing data;
- [epichains](https://github.com/epiverse-trace/epichains): transmission chain sizes and lengths, and their likelihoods;
- [superspreading](https://github.com/epiverse-trace/superspreading): exact results for overdispersed transmission;
- [pepbp](https://github.com/sophiemeakin/pepbp): post-exposure prophylaxis.

To these it adds multi-type transmission, and one set of functions that works on the same model for simulation, exact calculation and likelihood.
