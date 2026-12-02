# Julia 1.11+ public declarations — extensible API that is not exported.
# These names are part of the public surface for writing extensions, but
# are not brought into scope by `using EpiBranch` (call them qualified,
# e.g. `EpiBranch.initialise_state`).

# Draw a parameter given as a number, a distribution, a `Conditional` or a
# function, as every built-in delay, probability and attribute does. An
# extension reading its own such parameter should use this function too,
# with the same float conversion and function arguments. `resolve` is the
# same dispatch without the draw, for a likelihood that needs the
# distribution itself rather than a sample from it; `Conditional` is
# exported.
public sample_value, resolve

# Intervention interface: a package subtyping `AbstractIntervention`
# overrides these.
public initialise_individual!, initialise_episode!, resolve_individual!,
    on_infection_settled!, trace_contacts!, traces_contacts, traces_source,
    has_effect, time_aware, resolves_under_capacity, discovers_actions,
    proposes_actions, has_competing_risk, supplies_contacts, competing_risk, persistent_competing_risks,
    reset!, required_fields, infectious_removal_time, risk_applies,
    standing_block, analytic_offspring_effect, analytic_asymptomatic_share, may_lapse, prevents_contact
# What a tracer written outside the package needs to work with the built-in
# ones: ration its follow-up actions through whatever wraps it, learn that it
# is called for a ring member, and hand a traced contact over to `Isolation`.
public admit_trace_actions!, is_ring_hop, flag_for_isolation!,
    traced_isolation_time
# How the line list reports a state key.
public reported_value
# The built-in risk sources the guides link to, and the kernel trait for a
# kernel with mass at infinity.
public HostImmunity, AbortedInfection, infinite_draw_is_final
# End an infection early from any intervention hook, and read when it ended.
public abort_infection!, infection_aborted_time

# Prevent symptoms from any intervention hook, and read from when.
public prevent_symptoms!, symptoms_prevented_time

# Testing: `trajectory_value` reads the within-host trajectory stored by
# `within_host`. A new `AbstractAssay` defines `measure`.
public trajectory_value, measure, measure_loglik

# Isolation eligibility: whether an isolation time counts as a detection.
public records_isolation, isolation_reference_time

# Trace eligibility: a `TraceEligibility` subtype says which cases have
# their contacts traced (`is_eligible`) and from when (`trigger_time`).
# `GroupVaccination` reads the same two methods to decide when a group
# counts as having a case.
public is_eligible, trigger_time

# Pair kernels: the host records a kernel's hazards depend on, and the
# projection against which the race checks that declaration.
public watched_records, kernel_projection

# Routes that find their own contacts rather than listing them (a spatial
# kernel, or contact with everyone in an area): the race submits what
# `propose_along` proposes itself, and asks `route_pair_kernel` and
# `pending_beyond` only when it needs to.
public proposes_own_contacts, propose_along, route_pair_kernel, pending_beyond

# Mass action, the reference route that proposes its own contacts: a
# `MassAction` reach for a closed population (what `HomogeneousProcess` and
# `MixingProcess` build), and the hazard schedule a pairwise likelihood reads
# for it. `resume_route!` and `resumable_route` are the hooks a route
# declaring `proposes_own_contacts` uses to redraw a window capped at the time
# limit of the run when a later `simulate(model, state; max_time)` resumes the race.
public MassAction, mass_action_schedule, resume_route!, resumable_route

# Transmission-model interface. A new process subtypes `TransmissionModel`
# and extends these seam methods:
#   - candidate generation: `generate_offspring` (offspring-driven) or
#     `contacts_of` (structure-driven), both exported;
#   - `initialise_state` to build its starting population;
#   - `interventions`, `attributes`, `observation` to return the model
#     inputs it carries;
#   - `population_size`, `n_types`, `model_generation_time` metadata;
#   - `transmission_risks` to contribute per-pair competing risks (e.g. a
#     network's per-edge probability), resolved alongside the built-ins.
public initialise_state, interventions, attributes, observation, recorder,
    population_size, population, SinglePopulation, GroupedPopulation, n_types,
    model_generation_time, transmission_risks
# The two remaining layers of a `ModelSpec`, alongside the four above: the
# within-host progression and the transmission model it wraps.
public progression, process
# The rule that gives a model the count-level path of `simulate`.
public count_rule, AbstractCountRule, CountRule, CountRules, OffspringCountRule
public compact
public case_definition
# The two hooks of a case definition written outside the package.
public classify_case, relevant_events

# Helpers an `initialise_state` / `contacts_of` builds on, so a model never
# touches the engine's bookkeeping directly.
public new_state, add_individuals!, seed!, get_generation_time, reads_settled_state,
    transmission_time

# The per-`(id, purpose)` generator a draw belonging to one person or one pair
# should use, so `CommonRandomNumbers` keeps two runs on the same draws until
# one of them changes what happens. `CommonRandomNumbers` is exported.
public stream

# Resolve a case's natural history (the model's `progression`). The engine calls
# this for every new case; a model running its own simulation loop calls it.
public transition_time, resolve_transitions!, transition_loglik, transition_term,
    censor_after_outcome!

# Apply the model's observation to a finished state (the simulation side of the
# observation protocol; `observe` is the exported analytical side). The engine
# calls this after a run; a model running its own simulation loop calls it.
public apply_observation!

# Types a model constructs or dispatches on.
public NoGenerationTime

# An `InfectionLayer` subtype names who could have infected whom, which lets the
# pairwise likelihood enumerate its (susceptible, possible infector) pairs.
public contact_structure, followup_end, condition_mask
# A subtype holding per-host times under a name of its own overrides this
# rather than have the likelihood read a fixed field name off it.
public host_times

public pair_kernel
# A calendar schedule for a `PairKernel` implements `calendar_multiplier`, and
# either `next_calendar_break` (piecewise constant, the default shape) or a
# `calendar_shape` method returning `SmoothCalendar()`.
public calendar_multiplier, next_calendar_break, calendar_shape,
    PiecewiseConstantCalendar, SmoothCalendar
public infection_likelihood_compatible
# Traits the closed forms ask instead of matching `Reporting` and
# `clinical_presentation` by type.
public reporting_probability, reporting_from, onset_law
public susceptibility_components, susceptibility_host_times, HazardScaling,
    binding_release, removal_gap_host_times, removal_gap_host_times_withdrawn,
    removal_block_probability, record_removal!, revise_removal!, withdraw_removal!,
    removal_stretches
public InterventionAction, intervention_actions, action_draw!, action_cache,
    apply_actions!, action_candidates, acts_on_population, offers_when_due, gates_on_population_clock,
    needs_contacts, population_ledger, protected_share,
    may_revise, is_settled

# Pairwise survival likelihood: how its two accumulation passes group rows
# into a result. `pairwise_surv_loglik` and `pairwise_surv_loglik_by_component`
# are the two built-in groupings; a new one is a `PairwiseReduction` subtype
# with `ngroups` and `group` methods, run with `pairwise_reduce`, no further
# change to the package.
public PairwiseReduction, ngroups, group, pairwise_reduce

# Vaccine effect modes: a new mode defines `realised_efficacy`, and overrides
# `realise_prior_dose!` only to change what a dose recorded before the run gets.
public realised_efficacy, realise_prior_dose!

# Custom vaccinations: every `AbstractVaccination` defines `vaccine_effect`.
# `dose_action` is the `InterventionAction` a custom `intervention_actions`
# method returns per candidate; `record_dose!` records a dose directly,
# outside the action protocol. `record_effect_draws!` is the hook for an
# effect only some vaccinations have, drawing and storing it through
# `store_draw!` and reading it back through `dose_value`.
public vaccine_effect, dose_action, record_dose!
# `record_capacity_use!` tells a capacity wrapper of a use made outside an
# action it admitted.
public record_capacity_use!
public record_effect_draws!, store_draw!, dose_value

# Stopping rules: a rule bounds a structure-driven run's time through
# `time_bound` and its generation depth through `generation_bound`, and says
# through `honoured_without_should_stop` whether those two bounds apply it in
# full, without the run having to poll `should_stop` after each settled case.
public time_bound, generation_bound, honoured_without_should_stop

# Vaccine effect modes: whether a mode's protection can be given a `waning`
# curve, which also tells a continuous-time race whether the block it composes
# is certain for good.
public supports_waning

# Contact recorder: whether a continuous-time race should keep drawing a
# pair's contacts after a standing block would otherwise end them.
public records_contacts

# Whether a `RouteWindow` is cut by whatever the composed interventions remove
# the case at.
public removed_by_interventions

# The run seam a model with its own simulation loop defines, and the public
# wrapper around its construction: it resolves `max_time` from the run's
# `SimOpts` and reconciles the aggregate bookkeeping, so a single-race model
# never touches `_max_time` or `_reconcile_sellke_bookkeeping!` directly.
public simulate_once, sellke_race!

# The state a case's infectious window opens at, derived from the composed
# progression.
public infectious_from

# A fixed-population structure written outside the package: subtype
# `FixedPopulationProcess` for the shared defaults, say through `process_window`
# which states open and close its window, whether it takes `initial_cases` and
# seeds them with `seed_initial_cases!`, and whether the `max_cases` and
# `max_generations` defaults apply.
public FixedPopulationProcess
public process_window
public supports_initial_cases
public validate_initial_cases
public validate_initial_case_ids
public seed_initial_cases!
public honours_termination_controls
public validate_process_windows
public warn_uncovered_terminal_states

# Building and checking an infection layer from a simulated outbreak: the
# per-host columns, the removal-stretch columns the likelihood reads under
# `REMOVAL_STRETCHES_KEY` and `LEAKY_REMOVAL_STRETCHES_KEY`, and the checks that
# refuse a model the layer cannot represent.
public infection_layer_columns
public layer_host_times
public validate_infection_likelihood
public validate_removal_gap_keys
public REMOVAL_STRETCHES_KEY
public LEAKY_REMOVAL_STRETCHES_KEY

# Hooks the extending guides ask a package to define for its own
# intervention, trace rate, delay or action.
#   - `keep_active` says which targets an intervention still acts on;
#   - `traces` and `apply_trace!` are the methods behind `TraceRate` and
#     `TraceAction`;
#   - `capacity_key`, `capacity_time_key`, `held_until` and
#     `refused_action` are what a capacity-limited intervention defines;
#   - `InterventionWrapper` is the supertype of a wrapper of your own.
public keep_active
public traces
public apply_trace!
public capacity_key
public capacity_time_key
public held_until
public protected_by_doses
public gives_group_doses
public dose_group_key
public dose_efficacy
public dose_mode
public dose_coverage
public dose_delay
public dose_delay_to_immunity
public dose_waning
public refused_action
public InterventionWrapper

# Offspring and vaccination hooks named in the guides: how a model draws the
# offspring of a case and says whether that law is unchanged by the
# interventions in the run, the effect mode and dose label of a vaccination,
# and the helper that populates a state lazily.
public draw_offspring
public offspring_law_unchanged
public has_single_type_law
public lazily_populate!
public effect_mode
public dose_label

# What a structure-driven model with its own infection layer needs, as
# `EpiHouseholds` and `EpiNetwork` use them (see "Seeding and the infection
# layer" in the new-structures guide).
# The community hazard protocol: `_ext_active` says whether a source is in force,
# `_ext_prepare` and `_ext_survival_of` turn it into per-person survival
# distributions, `_ext_draw` draws an introduction time, `_ext_partype` gives the
# number type, and `_check_external` and `_normalise_external` validate and
# normalise what a constructor is given.
public _ext_active, _ext_prepare, _ext_draw, _ext_survival_of, _ext_partype,
    _check_external, _normalise_external
# The window of a community hazard and of the observation: constructors check
# `obs_end`, and a simulation or likelihood with an active hazard needs it finite.
public _check_obs_end, _check_finite_obs_end
# Seeding: reading which hosts were chosen initial cases, from a layer or a
# simulation, and placing them in a candidate table.
public seeded_hosts, _seeded_column, _seeded_mask, _seed_candidates!
# Building a layer's fields, a state's population, and a pair's contact interval.
public _infection_layer_fields, _populate!, _state_pair_kernel
