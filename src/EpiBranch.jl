module EpiBranch

using DataAPI: DataAPI
using DataFrames
using Dates
using Distributions
using LinearAlgebra: LinearAlgebra, Diagonal, Symmetric, eigvals
using QuadGK
using Random
using SpecialFunctions
using SurvivalDistributions: SurvivalDistributions, cumhazard, loghazard, hazard

# Docstring templates (must come before any docstrings)
include("docstrings.jl")

# Core types
include("individual_state.jl")
include("types.jl")
include("population.jl")
include("mixing_values.jl")
include("state_accessors.jl")
include("removal_records.jl")
include("symptom_protection.jl")
include("options.jl")
include("distributions.jl")
include("timing.jl")
include("pair_kernels.jl")
include("utils.jl")
include("streams.jl")

# Intervention interface (must come before models that use it)
include("interventions/interface.jl")
include("interventions/contact_tracing.jl")
include("interventions/isolation.jl")
include("interventions/vaccine_effect.jl")
include("interventions/vaccine_draw.jl")
include("interventions/ring_vaccination.jl")
include("interventions/group_vaccination.jl")
include("interventions/mass_vaccination.jl")
include("interventions/wrapper.jl")
include("interventions/scheduled.jl")
include("interventions/per_group.jl")
include("interventions/capacity.jl")
include("interventions/held_capacity.jl")
include("interventions/on_routes.jl")
include("interventions/actions.jl")

# Clinical transitions — case-state Markov chain layered on the
# intervention framework. Same hook shape as interventions; sibling
# abstract type so the public API can keep `interventions=` and
# `transitions=` namespaces distinct.
include("transitions/interface.jl")
include("transitions/transition.jl")
include("transitions/reporting.jl")
include("transitions/hospitalisation.jl")
include("transitions/outcome.jl")
include("transitions/event_step.jl")
include("transitions/testing.jl")

# Signals: population quantities read off a simulated state, which every
# engine that produces one can compute (transition counts per step,
# prevalence of a state).
include("signals.jl")

"""
    generate_offspring(model, parent, state) -> count

How many contacts the case `parent` makes, before susceptibility and
interventions decide which of them are infected: one number, or one number per
type in a multi-type model. Defined by a new transmission model in which every
contact is a new person. The simulation calls it once for each case, when the
case's infection is decided, then creates that many contacts and times each
from [`model_generation_time`](@ref EpiBranch.model_generation_time), so the
model itself does not create people, time infections or apply interventions.
The built-in branching process draws its counts from its offspring
distribution directly.

A model that declares
[`EpiBranch.reads_settled_state`](@ref)`(::YourModel) = false` is also asked
about a traced person who has not settled, when a ring of contact tracing
reaches them. That person may never be infected and has no clinical state yet,
so the count must not read either. If they later settle as a case, that count
is the one used.

A model whose contacts are people who already exist, such as a contact network
or households, defines [`contacts_of`](@ref) instead.
"""
function generate_offspring end

# Public API declarations (Julia 1.11+)
@static if VERSION >= v"1.11"
    include("public.jl")
end

# Observation models (state-space slot), the contact recorder (output slot)
# and the model inputs (interventions, attributes, observation) that every
# process stores. Defined before the process types so their constructors
# can store them.
include("observation_models.jl")
include("contact_recorder.jl")
include("model_inputs.jl")
include("introductions.jl")

# Transmission models
include("models/branching_process.jl")
include("models/renewal_offspring.jl")
include("models/multi_type_offspring.jl")

# Observation helpers (thinned chain-size distribution, dispatch on the
# model's observation model)
include("observation.jl")

# Simulation engine
include("simulation.jl")
include("race_helpers.jl")
include("population_building.jl")
include("risk_sources.jl")
include("attributes.jl")
include("field_validation.jl")
include("state_space.jl")

# The infectious window shared by fixed-population processes and routes.
include("models/fixed_population.jl")

# Transmission-route windows: the unit that lets one case carry several routes,
# each opening and closing on different states of its natural history. Defined
# before the race, which dispatches on them.
include("route_window.jl")

# Sellke/Dijkstra continuous-time race primitive (shared by structure-driven
# models over a finite, depleting set of nodes, e.g. household cliques).
include("event_queue.jl")
include("race_draws.jl")
include("standing_blocks.jl")
include("race_closing.jl")
include("sellke.jl")
include("race_watches.jl")

# Mass-action contacts as a route of the race, and the closed population that
# mixes that way, HomogeneousProcess.
include("mass_action.jl")
include("offspring_route.jl")
include("contacts_route.jl")
include("models/homogeneous.jl")
include("models/mixing.jl")

# ModelSpec: compose a process with its forcing/observation layers.
include("model_spec.jl")
include("observed_cases.jl")
include("case_definition.jl")

include("models/campaign_doses.jl")
include("models/population_doses.jl")

# Output
include("output/linelist.jl")
include("output/tracing.jl")
include("output/chains.jl")
include("output/generation_intervals.jl")
include("output/summary.jl")
include("output/plots.jl")
include("analytical/poisson_mixtures.jl")
include("models/count_simulation.jl")

# Analytical
include("analytical/reproduction_number.jl")
include("analytical/extinction.jl")
include("analytical/multi_type.jl")
include("analytical/chain_distributions.jl")
include("analytical/data_types.jl")
include("analytical/likelihood.jl")
include("analytical/superspreading.jl")
include("analytical/generating_function_offspring.jl")
include("analytical/fitting.jl")
include("analytical/cluster_mixed.jl")
include("analytical/isolation_offspring.jl")
include("analytical/end_of_outbreak_probability.jl")
include("analytical/incidence_moments.jl")
include("analytical/signal_likelihood.jl")

# Contact-matrix inputs: stratified arrays, mixing rates and file readers.
include("contact_matrices.jl")

# Distribution wrappers so models work directly with Turing's `~`.
include("likelihood_dists.jl")

# Pairwise survival likelihood of an infection layer over any contact structure
# (households, networks), shared by the structure-driven companion packages.
include("pairwise_survival.jl")
include("lapsing_removals.jl")
include("susceptibility_effects.jl")
include("pairwise_layout.jl")
include("external_hazards.jl")
include("pairwise_evaluation.jl")
include("susceptible_mixtures.jl")
include("pairwise_reductions.jl")
include("routed_likelihood.jl")

# Natural-history likelihood of a ModelSpec's progression, the counterpart to
# the pairwise survival likelihood above.
include("progression_likelihood.jl")

# The serial interval between a linked pair, for fitting timing data; the
# method lives in a package extension (see the file for why).
include("serial_interval.jl")

# Transmission over a fixed contact structure: a contact network and a
# population of households, each on the shared continuous-time race.
include("networks/network_process.jl")
include("networks/routed_network.jl")
include("networks/network_simulate.jl")
include("networks/continue_with_infections.jl")
include("networks/likelihood.jl")
include("networks/routed_infections.jl")
include("households/household_process.jl")
include("households/household_simulate.jl")
include("households/likelihood.jl")
include("households/offspring.jl")
include("households/final_status_likelihood.jl")
include("models/mass_action_likelihood.jl")
include("score_function.jl")
include("decision_gradient.jl")

# Deprecated names, kept for one release.
@deprecate network_infections(state, model; kwargs...) infections(state, model; kwargs...)
@deprecate household_infections(state, model; kwargs...) infections(state, model; kwargs...)
@deprecate mass_action_infections(state, model; kwargs...) infections(state, model; kwargs...)
@deprecate routed_network_infections(state, model; kwargs...) infections(state, model; kwargs...)
@deprecate compile_household_pairs(args...; kwargs...) compile_contact_pairs(args...; kwargs...)
Base.@deprecate_binding RoutedNetworkInfections RoutedInfections

# Exports — types
export AbstractCaseDefinition, ClinicalCaseDefinition
export CaseHistory, event_time, has_happened
export case_classification, case_classification_changes
export TransmissionModel, BranchingProcess, Infectiousness, OffspringTimes,
    RenewalOffspring,
    HomogeneousProcess, MixingProcess, ModelSpec
export StratifiedContacts, flatten_contacts, contacts_from_table, mixing_rate
export Mixing, FrequencyDependent, DensityDependent
export read_contacts, ContactFileFormat, CSVFormat, NetCDFFormat
export epicurve, chain_size_plot, containment_plot, end_of_outbreak_plot
export transmission_timing, implied_R
export state_from_cases, continue_with_infections!
export Individual, InfectionEpisode, close_episode!, SimulationState
export AbstractSimulationState, CountSimulationState, individuals
export SimOpts
export AbstractStoppingRule, Extinction, MaxCases, MaxGenerations, MaxTime, should_stop
export AbstractIntervention, Isolation, ContactTracing, SourceTracing
export IsolationEligibility, SymptomaticOnly, AllCases
export IsolationTrigger, AfterSymptomOnset, AfterPositiveTest, AtTestTime, FirstOf, LastOf
export is_eligible_for_isolation
export TraceEligibility, SymptomaticParent
export OnSymptomOnset, OnLabConfirmation, OnIsolation, TraceEveryone, TraceNobody
export PreviouslyTraced
export AnyOf, AllOf, NoneOf
export TraceRate, ConstantRate
export TraceAction, Quarantine, FlagOnly, RecordOnly
export AbstractVaccination, VaccineEffect, RingVaccination, MassVaccination,
    GroupVaccination, AbstractDosing, RandomDosing,
    SusceptibleDosing, FavourVaccinated
export AbstractVaccineEffect
export Scheduled, Risk
export AbstractTrigger, is_triggered!, trigger_can_lapse, required_transitions,
    infection_threshold, Infections, ReportedCases, opened_at, After
export PerGroup, CapacityConstrained, capacity_usage, default_capacity_priority
export RefusalPolicy, DropRefused, DeferRefused
export UnusedBudget, CarryOver, ExpireUnused
export HeldCapacity, held_usage, release_capacity!
export OnRoutes
export RouteWindow, window_open, window_close
export is_active, intervention_time
export AbstractClinicalTransition, Transition, Reporting, Hospitalisation, Death, Recovery
export Testing, AbstractAssay, Assay, DetectionProbability, within_host
export is_terminal, ends_clinical_course, terminal_event, terminal_target, produced_states, exclusive_probabilities
export Signal, TransitionCount, Prevalence
export ObservationModel, NoObservation, MinimumSize, ChainDetection,
    observe
export ContactRecorder, NoContactRecorder, ExposedContactRecorder
export single_type_offspring

# Exports — sentinel types
export Population, NoPopulation, NoAttributes, NoTypeLabels
export NoAgeDistribution, NoCases

# Exports — accessors
export onset_time, incubation_period, outcome_time, is_isolated, isolation_time,
    isolation_release_time, is_traced, is_quarantined
export is_vaccinated, immunity_time, disease_efficacy, vaccine_efficacy, is_asymptomatic,
    is_test_positive, is_infected, susceptible_again_time
export individual_type, set_isolated!, clear_isolated!

# Exports — distributions
export NegBin, scale_distribution, incubation_linked_generation_time, HazardKernel,
    ProfileKernel, Conditional
# Parent type of every chain-size law, so a user-defined one gets
# `loglikelihood(::ChainSizes, ...)` for free by subtyping it.
export ChainSizeLaw
# Process-side chain-size distributions (closed forms for offspring specs).
# Reach `GammaBorel`/`PoissonGammaChainSize` via `chain_size_distribution`;
# only the standalone `Borel` and the dispatch entry point are exported.
export Borel, chain_size_distribution
# Chain-size law with a separate offspring distribution for the index case.
export IndexChainSize
# Observation-side chain-size distribution (binomial thinning of any base)
export ThinnedChainSize, TruncatedChainSize, DetectedChainSize

# Exports — attributes functions
export clinical_presentation, demographics, age_bands, transmission_traits, groups,
    group_attribute, vaccine_acceptance

# Exports — simulation
export outbreak_state_space
export simulate, susceptible_fraction, realise!
export CommonRandomNumbers
export generate_offspring, contacts_of

# Exports — output
export event_time_metadata, linelist, censor_linelist, contacts, chain_statistics, compute_trace_level!
export realised_generation_interval, realised_generation_intervals,
    realised_serial_interval, realised_serial_intervals
export containment_probability, containment_difference, is_extinct, generation_R, weekly_incidence, incidence, scenario_sweep
export summarise

# Exports — analytical
export reproduction_number
export extinction_probability, epidemic_probability, emergence_probability
export proportion_transmission, proportion_cluster_size, heterogeneous_contact_R
export proportion_cases_individual, proportion_cases_offspring
export probability_contain

# Exports — unified inference interface
export OffspringCounts, ChainSizes, ChainSizeClasses, ChainLengths
export SignalSeries, SignalData
export incidence_moments
# Entry points returning a Distribution that wraps a model; use with
# Turing's `~`. `chain_size_distribution` is already exported above.
export chain_length_distribution, offspring_distribution
export ClusterMixed, ChainSizeMixture
export PoissonLognormal, PoissonWeibull
export GeneratingFunctionOffspring
# Real-time mixture: per-cluster "is finished?" weight
export end_of_outbreak_probability, end_of_outbreak_inputs
# Pairwise survival likelihood over a contact structure
export IntroducedCases, IntroductionHazard, introductions
export PairKernel, PairContext, Steps, Seasonal, record_kernel, LayerHost
export RoutedInfections, RoutedMassActionHazard
export InfectionLayer, PairwiseSurvivalData, ContactPairsLayout, MassActionHazard, SumHazard
export compile_contact_pairs, pairwise_surv_loglik, pairwise_surv_loglik_by_component
export score_function_gradient, decision_gradient
export pairwise_surv_loglik_hosts, pairwise_affected_hosts, pairwise_surv_loglik_change
export ConditionOn, RecruitedIndex, EarliestInfected
# Progression (natural-history) likelihood
export progression_loglik

# Serial interval between a linked pair (see ext/EpiBranchCensoredDistributionsExt.jl)
export serial_interval

# Network and household models. `NetworkProcess(graph, kernel)` for a
# Graphs.jl graph is in ext/EpiBranchGraphsExt.jl.
export NetworkProcess, RoutedNetwork
export infections, NetworkInfections
export network_infections, routed_network_infections
export HouseholdProcess, household_sizes, household_members
export HouseholdInfections, household_infections
export MassActionInfections, mass_action_infections
export HouseholdPairsLayout, compile_household_pairs, RoutedNetworkInfections
export HouseholdOffspring, household_offspring, household_offspring_law
export household_final_size
export HouseholdFinalStatuses

include("precompile.jl")

end # module
