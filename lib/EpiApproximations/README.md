# EpiApproximations.jl

Mean-field, linear-noise and hybrid approximations of a closed population, built on [EpiBranch.jl](https://github.com/epiforecasts/EpiBranch.jl).

`MeanFieldProcess` integrates the deterministic SIR equations and `LinearNoiseProcess` adds a Gaussian covariance around that path. `MixingMeanFieldProcess` and `MixingLinearNoiseProcess` do the same for a population with several mixing groups, built from the `ModelSpec` they approximate, including a `GroupVaccination` campaign and initial immunity. `HybridProcess` runs an exact model while the outbreak is small and hands over to an approximation once it is large. All of them share `simulate(model, state; max_time)` with the exact simulation, so a Kalman or particle filter can run on any of them.

```julia
using EpiBranch, EpiApproximations

mean_field = MeanFieldProcess(;
    population_size = 5000, transmission_rate = 0.4, removal_rate = 0.2)
state = simulate(mean_field; n_initial = 5, max_time = 20.0)
```

The approximations were originally part of EpiBranch.jl and were split into this subpackage so the core package keeps one route to counts, the daily-count path of `simulate`.
