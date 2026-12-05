# Choosing an inference method

For each kind of data, the table gives a suitable method, its simulation-based calibration result, the cost of a fit, and when it fails. Costs are rough.

| Data | Method | Calibration | Cost | Fails when | Tutorial |
|:-----|:-------|:------------|:-----|:-----------|:---------|
| Offspring counts, chain sizes or chain lengths | Exact likelihood with maximum likelihood or NUTS | Exact | Fast | Interventions shorten chains, so the exact likelihood no longer applies | [Inference](@ref) |
| Chain sizes under interventions | Simulated likelihood with a sampler that tolerates noise | Not assessed here | Simulates the whole model at each evaluation | The likelihood estimate is too noisy for the sampler | [Inference under interventions](@ref) |
| Households: symptom onsets, infection times unobserved | Metropolis-within-Gibbs over the unobserved infection times, using [AdvancedMH.jl](https://github.com/TuringLang/AdvancedMH.jl) directly | Calibrated | About 3 s per fit at 40 households | The infection-time chain mixes slowly, so check the trace | [Fitting with unobserved infection times](@ref) |
| Households: infection times observed | Pairwise likelihood with NUTS | Exact for the pairwise model | Fast | Infection times are in fact uncertain | [The pairwise likelihood](@ref) |
| Households: final statuses only | [`HouseholdFinalStatuses`](@ref) likelihood | Exact | Fast | The final-size recursion is expensive for very large households | [Final statuses only, with no infection times](@ref) |
| Small daily counts | Particle MCMC, or neural posterior estimation with [NeuralEstimators.jl](https://github.com/msainsburydale/NeuralEstimators.jl) used directly | Not reported here | Particle MCMC simulates many particles per evaluation; neural estimation pays once to train, then fits are fast | Particle MCMC: too few particles make the likelihood noisy and the chain stick. Neural estimation: data outside the training range | [Filtering an outbreak over time](@ref) |
| Large daily counts, from about 50 initial cases | Kalman filter | Calibrated | About 77 µs per likelihood evaluation, whatever the population size | Fewer initial cases, where the Gaussian approximation is poor | None yet |
| Complete counts in a fixed population | Chain binomial likelihood | Exact | Fast | The population is not fixed or counts are incomplete | [Daily counts without individuals](@ref) |
| Large networks | History matching to screen parameters, then ABC from one table of simulations for a posterior | Not reported here; history matching only rules out parameters | One table of simulations, reused for every fit | The table does not cover the plausible parameters | [Fitting on a network](@ref) |

## Methods to avoid

These approximations failed calibration:

- Pathfinder and variational inference, both mean-field and full-rank, gave intervals shifted away from the NUTS reference on household data. Use NUTS, or Metropolis-within-Gibbs where infection times are unobserved.
- Gaussian synthetic likelihoods on emulators failed calibration on networks. Use ABC from a table of simulations instead.

## Methods in other packages

NeuralEstimators.jl and AdvancedMH.jl are used directly, with no EpiBranch wrapper.

"None yet" in the table means there is no EpiBranch tutorial for the method.
