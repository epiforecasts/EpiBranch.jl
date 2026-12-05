# Choosing an inference method

For each kind of data, the table gives a method the tutorials show, when it fails, and where to read more. It reports no calibration results or timings: the tutorials do not give any.

| Data | Method | Fails when | Tutorial |
|:-----|:-------|:-----------|:---------|
| Offspring counts, chain sizes or chain lengths | Exact likelihood with maximum likelihood or NUTS | Interventions shorten chains: the exact likelihood no longer applies | [Inference](inference.md) |
| Chain sizes under interventions | Simulated likelihood with a sampler that tolerates noise | The likelihood estimate is too noisy for the sampler | [Inference under interventions](@ref) |
| Households: symptom onsets, infection times unobserved | Pairwise likelihood with NUTS, sampling each case's incubation delay alongside the parameters | No starting point where every case has a possible infector | [Fitting with unobserved infection times](@ref) |
| Households: infection times observed | Pairwise likelihood with NUTS | Infection times are in fact uncertain | [The pairwise likelihood](@ref) |
| Households: final statuses only | [`HouseholdFinalStatuses`](@ref) likelihood | Infection times are available, which this likelihood does not use | [Final statuses only, with no infection times](@ref) |
| Daily counts, followed over time | Bootstrap particle filter, whose log marginal likelihood is noisy because it comes from a finite number of particles | Too few particles | [Filtering an outbreak over time](@ref) |
| Networks | Pairwise survival likelihood, maximised over a grid of contact intervals | Removals depend on who infected whom, as with [`SourceTracing`](@ref) | [Fitting on a network](@ref) |

Methods without a tutorial yet, such as Metropolis-within-Gibbs over infection times, the Kalman filter, neural posterior estimation, history matching and ABC, are not covered here.
