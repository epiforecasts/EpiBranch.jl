# API reference

This page documents the functions and types of EpiBranch, grouped by what
they are used for. Most analyses need only a few of them:

- describe transmission with [`BranchingProcess`](@ref) and combine it with the
  natural history, interventions and population characteristics in a
  [`ModelSpec`](@ref);
- add control measures such as [`Isolation`](@ref), [`ContactTracing`](@ref)
  and [`RingVaccination`](@ref);
- run outbreaks with [`simulate`](@ref) and summarise them with
  [`containment_probability`](@ref), [`linelist`](@ref) or
  [`chain_statistics`](@ref);
- calculate exact results such as [`extinction_probability`](@ref) and
  [`chain_size_distribution`](@ref), and fit models to data with
  `loglikelihood`.

Delays and times are in whatever unit the delay distributions use; the
documentation uses days throughout. Names written as `EpiBranch.name` are not
made available by `using EpiBranch` and have to be written in full. A function whose name ends in `!`
changes one of its arguments in place. For the hooks called during a simulation,
that argument is the simulation state or the person being resolved, and the
first argument is the intervention, step or action the method is written for.
The last section, [For extension authors](@ref), lists what you need only to
write a new model, intervention or observation model.

## Transmission models

A transmission model says who infects whom and when. [`BranchingProcess`](@ref)
is the offspring-distribution model used by epichains and ringbp, optionally
with several types of case. [`HomogeneousProcess`](@ref) is a stochastic
SIR/SEIR epidemic in a closed population. [`MixingProcess`](@ref) is the same
in a population that mixes by group. [`NetworkProcess`](@ref),
[`RoutedNetwork`](@ref) and [`HouseholdProcess`](@ref) spread infection over a
fixed set of contacts. [`ModelSpec`](@ref) adds the rest of the scenario.

### Branching processes

```@docs
BranchingProcess
Infectiousness
OffspringTimes
RenewalOffspring
transmission_timing
implied_R
EpiBranch.MultiTypeOffspring
```

### Closed-population and mixing models

```@docs
HomogeneousProcess
MixingProcess
StratifiedContacts
mixing_rate
EpiBranch.ContactMatrixRate
```

### Reading contact matrices

```@docs
flatten_contacts
contacts_from_table
read_contacts
ContactFileFormat
CSVFormat
NetCDFFormat
```

### Network and household models

```@docs
NetworkProcess
RoutedNetwork
HouseholdProcess
household_sizes
household_members
```

### Introduced cases

```@docs
IntroducedCases
IntroductionHazard
introductions
```

### Model specification

```@docs
ModelSpec
single_type_offspring
EpiBranch.has_single_type_law
EpiBranch.offspring_law_unchanged
EpiBranch.reporting_probability
EpiBranch.reporting_from
EpiBranch.onset_law
```

## Population characteristics

Functions that give each case its characteristics when it is created: symptom
onset and asymptomatic status, age and sex, susceptibility and infectiousness,
group membership, and willingness to be vaccinated. Pass them to `ModelSpec` as
`attributes`.

```@docs
clinical_presentation
demographics
age_bands
transmission_traits
groups
group_attribute
vaccine_acceptance
```

## Clinical progression (natural history)

The steps of a case's natural history after infection, each with a probability
and a delay in days: becoming infectious after a latent period, symptom onset,
reporting, hospitalisation, recovery or death. Pass them to `ModelSpec` as
`progression`.

```@docs
AbstractClinicalTransition
Transition
Reporting
Hospitalisation
Death
Recovery
Testing
AbstractAssay
Assay
DetectionProbability
within_host
EpiBranch.trajectory_value
EpiBranch.measure
EpiBranch.measure_loglik
exclusive_probabilities
is_terminal
ends_clinical_course
terminal_event
terminal_target
EpiBranch.terminal_certainty
produced_states
progression_loglik
```

## Interventions

Control measures applied during an outbreak, passed to `ModelSpec` as
`interventions`. Isolation applies to cases; quarantine applies to traced
contacts who are not (yet) known cases.

```@docs
AbstractIntervention
```

### Isolation

```@docs
Isolation
IsolationEligibility
SymptomaticOnly
AllCases
IsolationTrigger
AfterSymptomOnset
AfterPositiveTest
AtTestTime
FirstOf
LastOf
```

### Contact tracing

Whose contacts are traced, what share of contacts is found, how long tracing
takes and what happens to a traced contact.

```@docs
ContactTracing
SourceTracing
TraceEligibility
OnSymptomOnset
OnLabConfirmation
OnIsolation
TraceEveryone
TraceNobody
PreviouslyTraced
SymptomaticParent
AnyOf
AllOf
NoneOf
TraceRate
ConstantRate
TraceAction
Quarantine
FlagOnly
RecordOnly
```

### Vaccination

Ring vaccination of traced contacts, mass vaccination of the population and
vaccination of a case's group, with leaky or all-or-nothing protection.

```@docs
AbstractVaccination
AbstractVaccineEffect
VaccineEffect
RingVaccination
MassVaccination
GroupVaccination
AbstractDosing
RandomDosing
SusceptibleDosing
FavourVaccinated
EpiBranch.dose_label
EpiBranch.required_dose
EpiBranch.has_required_dose
EpiBranch.required_dose_labels
```

### Timing and limited resources

Start or stop an intervention at a given time or case count, or cap how many
people it can reach in each period.

```@docs
Scheduled
is_active
AbstractTrigger
Infections
ReportedCases
opened_at
After
PerGroup
CapacityConstrained
capacity_usage
default_capacity_priority
UnusedBudget
CarryOver
ExpireUnused
RefusalPolicy
DropRefused
DeferRefused
HeldCapacity
held_usage
release_capacity!
```

## Transmission routes

A route of transmission, such as community, household or funeral contact, with
its own start, end and timing during a case's course of infection.

```@docs
RouteWindow
window_open
window_close
EpiBranch.removed_by_interventions
EpiBranch.route_contacts
OnRoutes
```

## Running simulations

[`simulate`](@ref) runs one outbreak or many. Stopping rules end a run early,
for example after a maximum number of cases or days. A run returns a
[`SimulationState`](@ref) holding one [`Individual`](@ref) per person in the
simulation: the cases and the contacts they exposed for a
[`BranchingProcess`](@ref), everyone for models with a fixed population.

To project an outbreak that has already started, build its state from a table
of the cases observed so far with
[`state_from_cases`](@ref) and continue it with
`simulate(model, state; max_time)`, or with a given number of infections in each type and day with [`continue_with_infections!`](@ref) on a count-level state, or by group on the state of a [`NetworkProcess`](@ref), a [`HomogeneousProcess`](@ref) or a [`MixingProcess`](@ref). The same function builds the state of an individual-level model from the daily infections of a count-level run, to add individual-level layers from some day on.

With RecipesBase loaded, as it is by Plots.jl, `plot(state)` draws the transmission tree of a [`SimulationState`](@ref): infection time on the horizontal axis, one row per case, and a line from each case to their infector.

```@docs
simulate
state_from_cases
continue_with_infections!
outbreak_state_space
SimOpts
AbstractStoppingRule
Extinction
MaxCases
MaxGenerations
MaxTime
AbstractSimulationState
SimulationState
CountSimulationState
EpiBranch.compact
EpiBranch.count_rule
EpiBranch.AbstractCountRule
EpiBranch.CountRule
EpiBranch.CountRules
EpiBranch.OffspringCountRule
individuals
Base.copy(::SimulationState)
Individual
EpiBranch.IndividualState
InfectionEpisode
CommonRandomNumbers
EpiBranch.stream
```

## Recording contacts

The continuous-time models (networks, households,
[`HomogeneousProcess`](@ref) and [`MixingProcess`](@ref)) stop simulating
contacts with a person an
intervention has protected for good, such as a vaccinated contact. A contact
recorder keeps simulating them and can log each one, through
[`records_contacts`](@ref EpiBranch.records_contacts). For a
[`BranchingProcess`](@ref), [`contacts`](@ref) already lists exposures that
did not infect; for a continuous-time model, attach an
[`ExposedContactRecorder`](@ref) to get the same, or write your own recorder
type for anything else you want logged.

```@docs
ContactRecorder
NoContactRecorder
ExposedContactRecorder
```

## Case definitions

A case definition classifies each case (confirmed, probable, suspected, or
whatever a surveillance system uses) from what has happened to them. Pass one
as the `case_definition` of a [`ModelSpec`](@ref). It is evaluated each
time an event is recorded on a case, such as symptoms, a trace or a test result.
The classification can therefore change over time, and
[`case_classification_changes`](@ref) lists each change with its time.
[`linelist`](@ref) shows the final classification as `case_classification`. A definition
of your own is a function `history -> label`, or a subtype of
[`AbstractCaseDefinition`](@ref) with an `EpiBranch.classify_case` method.

```@docs
AbstractCaseDefinition
ClinicalCaseDefinition
CaseHistory
event_time
has_happened
case_classification
case_classification_changes
EpiBranch.case_definition
```

## Information about each case

Read what happened to a simulated case: when symptoms began, whether and when
it was isolated, traced, quarantined or vaccinated, and how its infection
ended.

```@docs
onset_time
incubation_period
is_isolated
isolation_time
isolation_release_time
outcome_time
is_traced
is_quarantined
is_vaccinated
immunity_time
vaccine_efficacy
disease_efficacy
is_asymptomatic
is_test_positive
is_infected
susceptible_again_time
individual_type
```

## Output

Tables and summaries of simulated outbreaks: line lists, contact lists,
transmission chain statistics, containment probability, weekly incidence and
realised generation intervals.

```@docs
linelist
censor_linelist
event_time_metadata
EpiBranch.reported_value
contacts
chain_statistics
compute_trace_level!
realised_generation_interval
realised_generation_intervals
realised_serial_interval
realised_serial_intervals
containment_probability
containment_difference
is_extinct
generation_R
weekly_incidence
incidence
summarise
scenario_sweep
```

## Plots

Figures of simulation output. They are methods of a package extension, loaded with `using Makie` or a backend such as `using CairoMakie`.

```@docs
epicurve
chain_size_plot
containment_plot
end_of_outbreak_plot
```

## Offspring distributions

Distributions of the number of people each case infects. A [`BranchingProcess`](@ref) takes one as its offspring distribution, and the likelihoods in the Inference section fit them.

### Negative binomial

```@docs
NegBin
```

### Poisson mixtures

```@docs
PoissonLognormal
PoissonWeibull
```

### Reproduction number varying between chains

```@docs
ClusterMixed
```

## Closed-form results

Results calculated exactly from the offspring distribution, without
simulation: the reproduction number, extinction and epidemic probabilities,
superspreading summaries (as in the superspreading R package) and the
distribution of chain sizes (as in epichains).

### Reproduction number, extinction and superspreading

```@docs
reproduction_number
extinction_probability
epidemic_probability
emergence_probability
probability_contain
end_of_outbreak_probability
end_of_outbreak_inputs
proportion_transmission
proportion_cases_individual
proportion_cases_offspring
proportion_cluster_size
heterogeneous_contact_R
EpiBranch.analytic_offspring_effect
EpiBranch.analytic_asymptomatic_share
GeneratingFunctionOffspring
```

### Chain-size distributions

[`chain_size_distribution`](@ref) gives the probability of each final chain
size (the total number of cases descending from one introduction), calculated
exactly from the offspring distribution. [`Borel`](@ref) is the chain-size
distribution when each case infects a Poisson number of others.

```@docs
chain_size_distribution
Borel
```

#### Chain-size distribution types

These are returned by `chain_size_distribution` and are rarely built by hand.
`GammaBorel` is the chain-size distribution for negative binomial offspring.
`PoissonGammaChainSize` is the one for Poisson offspring whose mean varies
between chains following a gamma distribution. `HittingTimeChainSize` is the
exact chain-size distribution for any other discrete offspring law, from the
hitting-time theorem. `ChainSizeMixture` covers a reproduction number that
varies between chains.

```@docs
EpiBranch.GammaBorel
EpiBranch.PoissonGammaChainSize
EpiBranch.HittingTimeChainSize
ChainSizeMixture
Base.rand(::Random.AbstractRNG, ::ChainSizeMixture)
```

#### Chain-size distributions after observation

Chain-size distributions under an [observation model](@ref "Observation models"), for example when each case is reported with some probability or only chains of at least a given size are seen.

```@docs
ChainSizeLaw
ThinnedChainSize
Base.rand(::Random.AbstractRNG, ::ThinnedChainSize)
TruncatedChainSize
Base.rand(::Random.AbstractRNG, ::TruncatedChainSize)
DetectedChainSize
Base.rand(::Random.AbstractRNG, ::DetectedChainSize)
```

### A different offspring distribution for the index case

A chain whose index case has its own offspring distribution, for example a
chain started by an imported case, uses [`IndexChainSize`](@ref).

```@docs
IndexChainSize
Distributions.logpdf(::IndexChainSize, ::Integer)
Base.rand(::Random.AbstractRNG, ::IndexChainSize)
```

### Household reproduction number

The household reproduction number R\* is the expected number of other
households infected by one infected household. These functions give R\*, the
distribution of the number of households one household infects, and the final
size of the epidemic within a single household.

```@docs
household_offspring
HouseholdOffspring
household_offspring_law
household_final_size
```

## Inference

Fit models to outbreak data. Offspring counts, chain sizes and chain lengths
are fitted by likelihood; individual infection times from households or
contact networks are fitted by a pairwise survival likelihood.

### Data types

```@docs
OffspringCounts
ChainSizes
ChainSizeClasses
ChainLengths
```

### Several signals from one simulated path

A [`Signal`](@ref) reads a population quantity off a simulated
[`SimulationState`](@ref) over a reporting step: [`TransitionCount`](@ref)
(new cases per step) or [`Prevalence`](@ref) (cases currently in a state).
[`SignalData`](@ref) pairs several of these, each with a measurement density
of your own, and evaluates their likelihoods on one shared simulated path, rather
than letting separate `~` statements each simulate their own outbreak:

```julia
steps = 0.0:7.0:70.0
data = SignalData(
    steps,
    [
        SignalSeries(TransitionCount(:onset), v -> Poisson(v), reported_onsets),
        SignalSeries(Prevalence(:hospitalised), v -> Poisson(v), occupied_beds),
    ]
)
loglikelihood(data, model)
```

```@docs
Signal
TransitionCount
Prevalence
SignalSeries
SignalData
```

### Likelihood and fitting

`loglikelihood` works on each kind of outbreak data, so parameters can be
estimated by maximum likelihood or in a Bayesian model:

```julia
loglikelihood(OffspringCounts(data), Poisson(0.5))
loglikelihood(OffspringCounts(data), NegBin.(μ, 0.5))  # one distribution per case
loglikelihood(ChainSizes(data), NegBin(0.8, 0.5))
loglikelihood(ChainSizeClasses(lower, upper, counts), NegBin(0.8, 0.5))
loglikelihood(ChainLengths(data), Poisson(0.5))
loglikelihood(ChainSizes(data), model)   # interventions/observation read from model
```

The dot in `NegBin.(μ, 0.5)` applies `NegBin` to each element of `μ`, like
vectorised R code. With one distribution per case, each count is evaluated
against its own distribution, which allows case-level covariates such as
`NegBin.(exp.(X * β), k)`. For data that list only cases with at least one
secondary case, pass the zero-truncated distribution
`truncated.(offspring, 1, Inf)`; `Distributions.truncated` works with a single
distribution or with one per case.

For maximum-likelihood estimation, maximise `loglikelihood` with an optimiser
such as Optim.jl, or use Turing's `maximum_likelihood`; the same Turing model
containing `data ~ chain_size_distribution(model)` works for both. See the
[chains tutorial](@ref "Chain statistics, likelihood, and fitting") for
examples.

### Distributions for Bayesian fitting

These return the distribution of the data under a model, which can be written
on the right-hand side of `~` in a Turing.jl model (`data ~ ...`). Where no
exact formula exists, the distribution is estimated by simulation. The
[`chain_size_distribution`](@ref) entry above lists its exact methods.

```@docs
chain_length_distribution
offspring_distribution
```

### Incidence forecast

The mean and covariance of case counts per step (day, week, ...) under a
branching process, from the offspring and generation-time distributions
rather than simulated.

```@docs
incidence_moments
```

### Observation models

An observation model describes how outbreaks are detected or reported: for
example each case is reported with some probability, or only chains of at least a
given size are seen. Add one to a model with `observation = ...`.

```@docs
ObservationModel
NoObservation
MinimumSize
ChainDetection
observe
```

### Pairwise survival likelihood

The likelihood of data on who was exposed to whom and when, used to estimate
the contact interval or transmission rate from household or contact-network
studies with individual infection times. The contact interval is the time from
the start of the infector's infectious period to a contact that would infect
if nothing intervened.

```@docs
pairwise_surv_loglik
PairwiseSurvivalData
InfectionLayer
infections
score_function_gradient
decision_gradient
compile_contact_pairs
ConditionOn
RecruitedIndex
EarliestInfected
EpiBranch.seeded_hosts
ContactPairsLayout
MassActionHazard
SumHazard
RoutedMassActionHazard
PairKernel
EpiBranch.watched_records
EpiBranch.kernel_projection
Steps
Seasonal
record_kernel
PairContext
LayerHost
```

#### Household data

```@docs
HouseholdInfections
HouseholdPairsLayout
HouseholdFinalStatuses
```

#### Mass-action data

```@docs
MassActionInfections
Distributions.loglikelihood(::MassActionInfections, ::HomogeneousProcess)
```

#### Network data

```@docs
NetworkInfections
RoutedInfections
Distributions.loglikelihood(::NetworkInfections, ::NetworkProcess)
Distributions.loglikelihood(::RoutedInfections, ::RoutedNetwork)
```

### Serial interval likelihood

The distribution of the serial interval between a linked pair, for fitting
timing data such as serial intervals from contact-traced pairs. Available
once CensoredDistributions.jl and ConvolvedDistributions.jl are loaded,
through a package extension.

```@docs
serial_interval
```

## Distribution helpers

```@docs
scale_distribution
incubation_linked_generation_time
HazardKernel
ProfileKernel
Conditional
EpiBranch.resolve
```

## Population

The population is specified once and every model reads it.

### Population types

```@docs
Population
NoPopulation
EpiBranch.SinglePopulation
EpiBranch.GroupedPopulation
EpiBranch.population
```

### Mixing between groups

How the groups of a population meet is a mixing value, which a
[`BranchingProcess`](@ref) and a [`MixingProcess`](@ref) both take.

```@docs
Mixing
FrequencyDependent
DensityDependent
```

## Default placeholders

The values shown as defaults in signatures when a setting is left out, such as
`max_cases = NoCases()`, which means the same as `max_cases = nothing`.

```@docs
NoAttributes
NoTypeLabels
NoAgeDistribution
NoCases
EpiBranch.NoGenerationTime
```

## For extension authors

The entries below are for writing a new transmission model, intervention,
transition or observation model, and are not needed to run the models above.
[Extending EpiBranch](@ref "Extending EpiBranch") explains how they fit
together.

### Writing a transmission model

#### Core hooks

```@docs
TransmissionModel
EpiBranch.draw_offspring
EpiBranch.reads_settled_state
generate_offspring
contacts_of
EpiBranch.model_generation_time
EpiBranch.get_generation_time
EpiBranch.transmission_time
EpiBranch.transmission_risks
EpiBranch.infectious_from
EpiBranch.make_contact!
susceptible_fraction
```

#### Setting up the state

A transmission model defines [`initialise_state`](@ref EpiBranch.initialise_state)
to set up its starting population. The helpers listed after it create the
`SimulationState` and add the index cases.

```@docs
EpiBranch.initialise_state
EpiBranch.new_state
EpiBranch.add_individuals!
EpiBranch.lazily_populate!
EpiBranch.seed!
EpiBranch.seed_observed_cases!
EpiBranch.seed_candidates!
EpiBranch.seeded_column
realise!
close_episode!
```

#### Running its own loop

A model that runs its own simulation loop has two more to build on.
[`simulate_once`](@ref EpiBranch.simulate_once) runs one outbreak with the
modelling layers passed in rather than read off the model, and
[`sellke_race!`](@ref EpiBranch.sellke_race!) settles one continuous-time race
and brings the running totals of the state back into line afterwards.

```@docs
EpiBranch.simulate_once
EpiBranch.sellke_race!
EpiBranch.infection_layer_fields
EpiBranch.state_pair_kernel
EpiBranch.merge_stretches
```

#### Introductions from outside the model

```@docs
EpiBranch.community_hazard_active
EpiBranch.community_introduction_law
EpiBranch.prepare_community_hazard
EpiBranch.validate_community_hazard
EpiBranch.validate_introductions
EpiBranch.introduction_arrivals
EpiBranch.check_finite_community_end
```

#### Components of a model

A process that has its own interventions, population characteristics,
observation model, contact recorder or clinical progression, rather than
having them composed on with a [`ModelSpec`](@ref), defines
[`EpiBranch.interventions`](@ref), [`EpiBranch.attributes`](@ref),
[`EpiBranch.observation`](@ref), [`EpiBranch.recorder`](@ref) or
[`EpiBranch.progression`](@ref) to return them.
[`EpiBranch.process`](@ref) reads the model a `ModelSpec` wraps, and
[`EpiBranch.n_types`](@ref) the number of types of case a model has.

```@docs
EpiBranch.interventions
EpiBranch.attributes
EpiBranch.observation
EpiBranch.recorder
EpiBranch.progression
EpiBranch.process
EpiBranch.n_types
EpiBranch.population_size
```

#### Fixed-population models

```@docs
EpiBranch.FixedPopulationProcess
EpiBranch.process_window
EpiBranch.InfectiousWindow
EpiBranch.resolved_from
EpiBranch.honours_termination_controls
EpiBranch.supports_initial_cases
EpiBranch.host_count
EpiBranch.validate_initial_cases
EpiBranch.validate_initial_case_ids
EpiBranch.seed_initial_cases!
EpiBranch.validate_process_windows
EpiBranch.warn_uncovered_terminal_states
```

### Writing a route that proposes its own contacts

A route whose contacts are cheaper to sample than to list, such as a spatial
kernel over a large population, declares
[`EpiBranch.proposes_own_contacts`](@ref) and uses the functions below to find
its own contacts rather than listing them for the race to walk; see
[New transmission structures](@ref) for how they fit together.

```@docs
EpiBranch.proposes_own_contacts
EpiBranch.propose_along
EpiBranch.route_pair_kernel
EpiBranch.pending_beyond
EpiBranch.resume_route!
EpiBranch.resumable_route
EpiBranch.MassAction
EpiBranch.mass_action_schedule
```

### Stopping rules

```@docs
should_stop
EpiBranch.time_bound
EpiBranch.generation_bound
EpiBranch.honoured_without_should_stop
```

### Writing an intervention

#### Hooks

```@docs
EpiBranch.initialise_individual!
EpiBranch.initialise_episode!
EpiBranch.resolve_individual!
EpiBranch.on_infection_settled!
EpiBranch.on_late_trace!
EpiBranch.standing_effect
EpiBranch.reinstate_effect!
EpiBranch.trace_contacts!
EpiBranch.admit_actions!
EpiBranch.admit_trace_actions!
EpiBranch.is_ring_hop
EpiBranch.walk_origin
EpiBranch.walk_hops
EpiBranch.keep_active
EpiBranch.reset!
EpiBranch.required_fields
```

#### Traits and wrappers

```@docs
EpiBranch.traces_contacts
EpiBranch.traces_source
EpiBranch.removes_source
EpiBranch.removes_onsets
EpiBranch.trait_components
EpiBranch.has_effect
EpiBranch.time_aware
EpiBranch.resolves_under_capacity
EpiBranch.discovers_actions
EpiBranch.proposes_actions
EpiBranch.has_competing_risk
EpiBranch.supplies_contacts
EpiBranch.InterventionWrapper
EpiBranch.wrapped_intervention
```

#### Competing risks

```@docs
EpiBranch.competing_risk
Risk
EpiBranch.HostSusceptibility
EpiBranch.InfectorInfectiousness
EpiBranch.InfectiousSource
EpiBranch.AbortedInfection
EpiBranch.HostImmunity
EpiBranch.infectious_removal_time
EpiBranch.risk_applies
EpiBranch.standing_block
EpiBranch.may_lapse
EpiBranch.prevents_contact
EpiBranch.infinite_draw_is_final
```

#### Recording effects on a case

```@docs
intervention_time
EpiBranch.abort_infection!
EpiBranch.infection_aborted_time
EpiBranch.prevent_symptoms!
EpiBranch.symptoms_prevented_time
set_isolated!
clear_isolated!
EpiBranch.flag_for_isolation!
EpiBranch.traced_isolation_time
EpiBranch.traced_isolation_until
```

#### Isolation and contact tracing rules

```@docs
is_eligible_for_isolation
EpiBranch.isolation_reference_time
EpiBranch.records_isolation
EpiBranch.is_eligible
EpiBranch.trigger_time
EpiBranch.traces
EpiBranch.apply_trace!
```

#### Vaccination

```@docs
EpiBranch.vaccine_effect
EpiBranch.dose_action
EpiBranch.revisable_dose_action
EpiBranch.may_move_dose
EpiBranch.record_dose!
EpiBranch.record_effect_draws!
EpiBranch.store_draw!
EpiBranch.dose_value
EpiBranch.draw_protection
EpiBranch.blocked_probability
EpiBranch.blocked_onward_probability
EpiBranch.immunity_delay
EpiBranch.disease_protection
```

#### Interventions with limited resources

```@docs
EpiBranch.InterventionAction
EpiBranch.intervention_actions
EpiBranch.action_draw!
EpiBranch.action_cache
EpiBranch.apply_actions!
EpiBranch.action_candidates
EpiBranch.acts_on_population
EpiBranch.offers_when_due
EpiBranch.population_ledger
EpiBranch.doses_between
EpiBranch.protected_share
EpiBranch.gates_on_population_clock
EpiBranch.needs_contacts
EpiBranch.may_revise
EpiBranch.is_settled
EpiBranch.persistent_competing_risks
EpiBranch.capacity_key
EpiBranch.capacity_time_key
EpiBranch.record_capacity_use!
EpiBranch.refused_action
EpiBranch.held_until
EpiBranch.held_for
EpiBranch.protected_by_doses
EpiBranch.gives_group_doses
EpiBranch.dose_group_key
EpiBranch.dose_efficacy
EpiBranch.dose_coverage
EpiBranch.dose_delay
EpiBranch.dose_delay_to_immunity
EpiBranch.dose_waning
```

#### Start triggers

```@docs
is_triggered!
trigger_can_lapse
infection_threshold
required_transitions
```

### Writing a transition

```@docs
EpiBranch.resolve_transitions!
EpiBranch.transition_time
EpiBranch.censor_after_outcome!
EpiBranch.transition_loglik
EpiBranch.transition_term
```

### Population characteristics and recorded contacts

```@docs
EpiBranch.GroupAttribute
EpiBranch.records_contacts
EpiBranch.sample_value
```

### Writing a case definition

```@docs
EpiBranch.classify_case
EpiBranch.relevant_events
```

### Writing an observation model

An observation model defines [`observe`](@ref) for the closed-form likelihood
and `apply_observation!` for simulation.

```@docs
EpiBranch.apply_observation!
```

### Pairwise likelihood building blocks

The pieces a new hazard layer or removal rule uses to enter the [pairwise survival likelihood](@ref "Pairwise survival likelihood").

#### Calendar time

```@docs
EpiBranch.calendar_multiplier
EpiBranch.next_calendar_break
EpiBranch.calendar_shape
EpiBranch.calendar_bound
EpiBranch.remaining_hazard
EpiBranch.PiecewiseConstantCalendar
EpiBranch.SmoothCalendar
```

#### Evaluating the likelihood

```@docs
EpiBranch.pair_kernel
pairwise_surv_loglik_by_component
pairwise_surv_loglik_hosts
pairwise_affected_hosts
pairwise_surv_loglik_change
EpiBranch.infection_likelihood_compatible
EpiBranch.validate_infection_likelihood
EpiBranch.infection_layer_columns
EpiBranch.layer_host_times
```

#### Removal stretches

```@docs
EpiBranch.validate_removal_gap_keys
EpiBranch.REMOVAL_STRETCHES_KEY
EpiBranch.LEAKY_REMOVAL_STRETCHES_KEY
EpiBranch.binding_release
EpiBranch.removal_gap_host_times
EpiBranch.removal_gap_host_times_withdrawn
EpiBranch.removal_block_probability
EpiBranch.record_removal!
EpiBranch.revise_removal!
EpiBranch.withdraw_removal!
EpiBranch.removal_stretches
```

#### Susceptibility and infectiousness

```@docs
EpiBranch.susceptibility_components
EpiBranch.infectiousness_scaling
EpiBranch.susceptibility_host_times
EpiBranch.HazardScaling
```

#### Hosts and groups

```@docs
EpiBranch.contact_structure
EpiBranch.followup_end
EpiBranch.host_times
EpiBranch.PairwiseReduction
EpiBranch.ngroups
EpiBranch.group
EpiBranch.pairwise_reduce
EpiBranch.condition_mask
```
