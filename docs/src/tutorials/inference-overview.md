# Choosing an inference method

The table gives, for each kind of data, a method shown in the tutorials and the conditions under which it fails, with a link to the tutorial.

| Data | Method | Fails when | Tutorial |
|:-----|:-------|:-----------|:---------|
| Offspring counts, chain sizes or chain lengths | Exact likelihood with maximum likelihood or NUTS | Interventions shorten chains: the exact likelihood no longer applies | [Inference](inference.md) |
| Chain sizes under interventions | Simulated likelihood with a sampler that tolerates noise | The likelihood estimate is too noisy for the sampler | [Inference under interventions](@ref) |
| Households: symptom onsets, infection times unobserved | Pairwise likelihood with a slice sampler, sampling the incubation delay of each case alongside the parameters | NUTS diverges on this likelihood. The sampler also needs a starting point that gives every case a possible infector | [Fitting with unobserved infection times](@ref) |
| Households: symptom onsets, infection times unobserved | Metropolis-within-Gibbs over the infection times, using `pairwise_surv_loglik_change`, with the contact rate updated once per sweep | The infectious period varies between cases, while the example assumes a fixed one between infection and removal | [Fitting with unobserved infection times](@ref) |
| Households: infection times observed | Pairwise likelihood with NUTS | Infection times are in fact uncertain | [The pairwise likelihood](@ref) |
| Households: final statuses only | [`HouseholdFinalStatuses`](@ref) likelihood | Infection times are available but the likelihood ignores them | [Final statuses only, with no infection times](@ref) |
| Daily counts, followed over time | Bootstrap particle filter, with a noisy log marginal likelihood because the number of particles is finite | Too few particles | [Filtering an outbreak over time](@ref) |
| Networks | Pairwise survival likelihood, maximised over a grid of contact intervals | Removals depend on who infected whom, as with [`SourceTracing`](@ref) | [Fitting on a network](@ref) |
| Weekly counts on a large network, or households with unreported onsets: no tractable likelihood | Neural posterior estimation, trained on simulations | The data lie outside the range of the training simulations, or the model does not fit the data | [Neural posterior estimation](@ref) |
