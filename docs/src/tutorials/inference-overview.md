# Choosing an inference method

Start from what you have, then ask whether the model has interventions. Each leaf of the tree is the tutorial for that method.

**What do you have?**

- **Offspring counts, chain sizes or chain lengths**
  - Interventions in the model?
    - No: [Estimating R and k from counts and chain sizes](inference.md). The likelihood is exact, so maximum likelihood and NUTS both work. [Likelihood of chain data](chain-likelihood.md) covers under-reporting, size classes and other forms of chain data.
    - Yes: [Fitting under interventions](fitting-interventions.md). The likelihood is simulated, so use a sampler that tolerates noise.
- **Infection times in households**
  - Infection times observed: [The pairwise likelihood](@ref) with NUTS.
  - Infection times unobserved, symptom onsets only: [Fitting household data with unobserved infection times](household-fitting-unobserved.md), with a slice sampler or Metropolis-within-Gibbs.
  - Interventions in the model? Isolation and quarantine are recorded in the data and the likelihood allows for them, unless removal depends on who infected whom.
- **Infection times on a contact network**
  - [Fitting network data](network-fitting.md), by the pairwise survival likelihood.
  - Interventions in the model? As for households.
- **Final infection statuses only**
  - [Final statuses only, with no infection times](@ref), with the [`HouseholdFinalStatuses`](@ref) likelihood.
- **Daily counts**
  - [Filtering daily counts](filtering.md), with a bootstrap particle filter. The model it simulates can include interventions.

To differentiate simulated outcomes with respect to a parameter, see [Gradients](gradients.md).

The table gives, for each method, what it is and the conditions under which it fails.

| Data | Method | Fails when | Tutorial |
|:-----|:-------|:-----------|:---------|
| Offspring counts, chain sizes or chain lengths | Exact likelihood with maximum likelihood or NUTS | Interventions shorten chains: the exact likelihood no longer applies | [Estimating R and k from counts and chain sizes](inference.md) |
| Chain sizes under interventions | Simulated likelihood with a sampler that tolerates noise | The likelihood estimate is too noisy for the sampler | [Fitting under interventions](fitting-interventions.md) |
| Households: symptom onsets, infection times unobserved | Pairwise likelihood with a slice sampler, sampling the incubation delay of each case alongside the parameters | NUTS diverges on this likelihood. The sampler also needs a starting point that gives every case a possible infector | [Fitting household data with unobserved infection times](household-fitting-unobserved.md) |
| Households: symptom onsets, infection times unobserved | Metropolis-within-Gibbs over the infection times, using `pairwise_surv_loglik_change`, with the contact rate updated once per sweep | The infectious period varies between cases, while the example assumes a fixed one between infection and removal | [Fitting household data with unobserved infection times](household-fitting-unobserved.md) |
| Households: infection times observed | Pairwise likelihood with NUTS | Infection times are in fact uncertain | [The pairwise likelihood](@ref) |
| Households: final statuses only | [`HouseholdFinalStatuses`](@ref) likelihood | Infection times are available but the likelihood ignores them | [Final statuses only, with no infection times](@ref) |
| Daily counts, followed over time | Bootstrap particle filter, with a noisy log marginal likelihood because the number of particles is finite | Too few particles | [Filtering daily counts](filtering.md) |
| Networks | Pairwise survival likelihood, maximised over a grid of contact intervals | Removals depend on who infected whom, as with [`SourceTracing`](@ref) | [Fitting network data](network-fitting.md) |
