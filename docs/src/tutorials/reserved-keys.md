# Reserved keys

Each person has a few fixed fields that the simulation reads (their place in
the transmission tree, infection time, susceptibility and infectiousness), and
a dictionary, `ind.state`, holding everything else. Interventions, population
characteristics, clinical transitions and observation models each keep a few
named values (keys) there. The reasons for this split are in [Notes for
contributors](@ref "Individual state as an open dictionary").

Read a value with a one-line accessor that supplies a default when the value is
missing, such as `is_traced(ind) = get(ind.state, :traced, false)::Bool`.
`get(dict, key, default)` returns `default` when `key` is absent, and `::Bool`
asserts the type. For a time, keep the accessor generic in the number type so
that likelihoods can be differentiated through it:
`onset_time(ind::Individual{T}) where {T} = convert(T, get(ind.state, :onset_time, T(NaN)))`.
New code inside the package adds such accessors in `src/state_accessors.jl`
rather than calling `get(ind.state, ...)` directly.

## Table of reserved keys

The package reserves the keys below. Custom interventions and other packages
should choose names that do not clash with them. Keys starting with an
underscore are internal.

| Key | Type | Default | Set by | When set |
|---|---|---|---|---|
| `:infected` | `Bool` | `true` | Simulation | When infection is decided |
| `:infection_route` | `Symbol` | — | Simulation (models with routes; `:external` for a case from an `IntroductionHazard`, `:arrival` for a case from `IntroducedCases`) | When infection is decided |
| `:censor_until` | `Tuple` | `()` | Simulation (`BranchingProcess` with `Infectiousness` windows that name `until` states) | When a contact is created on a window with `until` states, which it names |
| `:index` | `Bool` | `false` | Simulation (continuous-time models) | When the case's infector is fixed; `true` for a case infected from outside the population |
| `:seeded` | `Bool` | absent | Simulation (household and network models) | When infection is decided; `true` only for a chosen `initial_case`, which is infected at day 0 whatever the risks and is not an introduction from outside |
| `:type` | `Int` | `1` | Simulation (multi-type) | When the contact is created |
| `:onset_time` | `Float64` | `NaN` | `clinical_presentation` | Creation |
| `:asymptomatic` | `Bool` | `false` | `clinical_presentation` | Creation |
| `:incubation_period` | `Float64` | — | `clinical_presentation` | Creation; drawn for an asymptomatic case too, as the time its onset would have happened |
| `:age` | `Real` | — | `demographics` | Creation |
| `:sex` | `Symbol` | — | `demographics` | Creation |
| `:group` | `Int` | — | `groups` | Creation |
| `:household` | `Int` | — | `HouseholdProcess` | Creation |
| `:isolated` | `Bool` | `false` | `Isolation`, `Quarantine` in `ContactTracing`/`SourceTracing` | `resolve_individual!` / `apply_trace!` |
| `:isolation_time` | `Float64` | `Inf` | `Isolation`, `ContactTracing`/`SourceTracing`'s `Quarantine` | `resolve_individual!` / `apply_trace!` |
| `:isolation_release_time` | `Float64` | `Inf` | `Isolation`, `ContactTracing`/`SourceTracing`'s `Quarantine` | `resolve_individual!` / `apply_trace!`; when the block ends |
| `:_removal_stretches` | `Vector{Tuple{Float64,Float64}}` | `[]` | `set_isolated!` | Internal. Removals recorded under the shared default key, as merged, sorted `(start, release)` pairs; a release of `Inf` means permanent removal |
| `:_isolation_stretches` | `Vector{Tuple{Float64,Float64}}` | `[]` | `Isolation` | `resolve_individual!`; internal. Stretches of perfect isolation, read separately from quarantine to preserve the route coverage of each intervention |
| `:_window` | `Int` | absent | Simulation (`BranchingProcess`) | `_offspring_contacts`; internal. The index of the `Infectiousness` window that made the contact. Set only when a window has `traceable < 1` or `contacts_from !== :infection` |
| `:_named` | `Bool` | absent | Simulation (`BranchingProcess`) | `_offspring_contacts`; internal. Whether tracing can name the contact. Drawn once when the contact is made, using the `traceable` of its window. Set together with `:_window` |
| `:_leaky_removal_stretches` | `Vector{Tuple{Float64,Float64}}` | `[]` | `Isolation` | `resolve_individual!`; internal. The stretches of a leaky isolation, apart from `:_removal_stretches`'s complete ones |
| `:_quarantine_stretches` | `Vector{Tuple{Float64,Float64}}` | `[]` | `ContactTracing`/`SourceTracing`'s `Quarantine` | `apply_trace!`; internal. The quarantine's own stretches, apart from the shared history |
| `:_lapsing_removal_keys` | `Tuple{Vararg{Symbol}}` | `()` | `record_removal!` | Internal. The keys under which a releasing stretch has been recorded, checked against `removal_gap_host_times` when the infection layer is built |
| `:_removal_handle_counter` | `Int` | `0` | `record_removal!` | Internal. Counts up so every entry gets its own handle |
| `:_removal_entries` | `Vector{Tuple{Int,Symbol,Float64,Float64,Bool,Bool}}` | — | `record_removal!`, `set_isolated!` | Internal. Every stretch ever recorded, as `(handle, key, start, release, isolation_span, unrecorded)`. Each key's merged `removal_stretches` cache is rebuilt from it on a `revise_removal!`/`withdraw_removal!` call; `isolation_span` entries (`set_isolated!`'s) are also folded to recompute `:isolation_time`, `:isolation_release_time` and `:_isolation_unrecorded` |
| `:_isolation_unrecorded` | `Bool` | `false` | `Isolation`, `ContactTracing`/`SourceTracing` | `resolve_individual!` / `apply_trace!`; internal. The isolation removes the case from transmission without counting as a detection |
| `:_isolation_handle` | `Int` | — | `Isolation` | `resolve_individual!`; internal. The handle of `Isolation`'s own entry, so `reset!` can withdraw exactly it |
| `:_isolation_flags_weighed` | `Int` | `0` | `Isolation` | `resolve_individual!` / `on_late_trace!`; internal. The number of the person's flags `Isolation` has weighed. A late trace acts only on flags it has not read |
| `:_isolation_refused` | `Vector{Tuple{Real, Real}}` | none | `Isolation` | `resolve_individual!` / `on_late_trace!`; internal. The spans of days, from the first up to but not including the second, for which a `Scheduled`, `CapacityConstrained` or `HeldCapacity` refused an isolation. A flag inside a span is not proposed again |
| `:_quarantine_removal_handles` | `Vector{Int}` | — | `ContactTracing`/`SourceTracing`'s `Quarantine` | `apply_trace!`; internal. The handles of every entry a quarantine has recorded, so a reset of the shared bookkeeping can withdraw each one. The `reset!` of a tracer withdraws only the entries listed under its own handles key |
| `:_quarantine_start` | `Float64` | — | `ContactTracing`/`SourceTracing`'s `Quarantine` | `apply_trace!`; internal. The start of the earliest quarantine entry still standing, which is the day a capacity is charged on |
| `:_trace_offered` | `Set{Tuple{UInt,Int}}` | — | `ContactTracing` | `trace_contacts!`; internal. The `(tracer, contact)` pairs already offered forward tracing. A later walk of the same contacts skips them and draws no new random numbers for them |
| `:test_positive` | `Bool` | `false` | `Isolation` | `initialise_individual!` and `initialise_episode!` |
| `:_post_isolation_transmission` | `Float64` | — | `Isolation` | `initialise_individual!` and `initialise_episode!`; internal. The share of transmission remaining after isolation. Drawn once per person if `post_isolation_transmission` is a `Distribution` or a function, and absent if it is a number |
| `:case_classification` | any | — | `ModelSpec`'s `case_definition` | After the run. The classification at the end of it, from the events up to `max_time` when the run has one; absent for a case never classified |
| `:_case_classification_changes` | `Vector{Tuple{Float64,Any}}` | — | `ModelSpec`'s `case_definition` | After the run; internal. Each change of classification with its time, read by `case_classification_changes` |
| `:traced` | `Bool` | `false` | `ContactTracing`, `SourceTracing` | `trace_contacts!` |
| `:quarantined` | `Bool` | `false` | `ContactTracing`, `SourceTracing` | `trace_contacts!` |
| `:_traced_isolation_time` | `Float64` | `Inf` | `ContactTracing`, or any intervention → `Isolation` | Internal hand-over, written by `flag_for_isolation!` and read by `traced_isolation_time`; may precede onset. `Isolation` holds it back to onset |
| `:_traced_isolation_windows` | `Vector{Tuple{Float64, Float64, Float64}}` | none | `ContactTracing`, or any intervention → `Isolation` | Internal, the `(time, until, delay)` of each flag, written by `flag_for_isolation!`; `traced_isolation_until` gives the latest `until` |
| `:trace_time` | `Float64` | — | `ContactTracing`, `SourceTracing` | `trace_contacts!`. The earlier of the trace times of the two tracers |
| `:_contact_trace_time` | `Float64` | — | `ContactTracing` | `intervention_time`; internal. The time at which `ContactTracing` traced the person |
| `:_source_trace_time` | `Float64` | — | `SourceTracing` | `intervention_time`; internal. The time at which `SourceTracing` traced the person |
| `:_contact_trace_handles` | `Vector{Int}` | — | `ContactTracing` | `reset!`; internal. The handles of the removal entries that `ContactTracing` created when tracing |
| `:_source_trace_handles` | `Vector{Int}` | — | `SourceTracing` | `reset!`; internal. The handles of the removal entries that `SourceTracing` created when tracing |
| `:_ring_remaining` | `Int` | `0` | `ContactTracing` (`depth > 1`) | `trace_contacts!`; internal |
| `:_ring_propagated` | `Bool` | `false` | `ContactTracing` (`depth > 1`) | `trace_contacts!`; internal |
| `:_ring_hop` | `Bool` | `false` | The ring walk (`depth > 1`) | Set and cleared around each `trace_contacts!` call in the ring walk; read through `is_ring_hop`. Marks an already-settled case the walk passes through. It is traced from as a ring member only and is not reseeded |
| `:_walk_origin` | `Int` | — | The ring walk (`depth > 1`) | Set and cleared around each `trace_contacts!` call in the ring walk, together with `:_ring_hop`; read through `walk_origin`. Holds the id of the case whose walk is running. `walk_origin` gives `id` outside the walk |
| `:_walk_hops` | `Int` | `0` | The ring walk (`depth > 1`) | `keep_active` for `ContactTracing`; read through `walk_hops`. Set on each member offered to `keep_active` and removed immediately afterwards. It holds the number of hops from the case, and the walk continues from a member only while this is below `depth`. `walk_hops` gives `0` outside the walk |
| `:traced_by` | `Int` | — | `ContactTracing` | `trace_contacts!` |
| `:trace_origin` | `Int` | — | `ContactTracing` | `trace_contacts!`; the case whose detection started the walk that reached the person |
| `:tracers` | `Vector{Int}` | — | `ContactTracing` | `trace_contacts!`, `compute_trace_level!`; every case whose trace reached the person |
| `:source_traced_by` | `Int` | — | `SourceTracing` | `trace_contacts!`; the reverse of `:traced_by` (names a *later*-infected node) |
| `:trace_level` | `Int` | — | `compute_trace_level!` | After the simulation |
| `:vaccinated[_<label>]` | `Bool` | `false` | `AbstractVaccination` | Creation / when a dose is admitted |
| `:vaccination_time[_<label>]` | `Float64` | `Inf` | `AbstractVaccination` | When a dose is admitted |
| `:vaccine_efficacy[_<label>]` | `Float64` | — | A dose recorded before the run, by a population characteristic | Creation. Read when a person's dose has no draw yet; the person's protection becomes a `:vaccine_draw` |
| `:vaccine_draw[_<label>]` | any (a `VaccineDraw` for `VaccineEffect`) | — | `AbstractVaccination` | When a dose is admitted: what the effect's `draw_protection` returned for the person. `vaccine_efficacy(ind)` reads the protection of a built-in draw |
| `:post_exposure_efficacy[_<label>]` | `Float64` | — | `RingVaccination` (varying `post_exposure_efficacy`) | When a dose is admitted |
| `:immunity_time[_<label>]` | `Float64` | — | `AbstractVaccination` | When a dose is admitted |
| `:disease_efficacy[_<label>]` | `NamedTuple` | — | `AbstractVaccination` (only when the dose has a `disease_efficacy`) | When a dose is admitted: the person's drawn entry for each state, 0 for a person the dose does not protect |
| `:disease_protection` | `Vector` | — | Derived from the per-dose `:disease_efficacy[_<label>]` entries | When a dose is admitted or removed; internal. Each dose's immunity time with its entries, which a transition into a state reads |
| `:symptom_protection_time[_<label>]` | `Float64` | — | `AbstractVaccination` (when the dose's symptom draw succeeds) | When a dose is admitted |
| `:symptom_prevented_from` | `Float64` | — | Any intervention, through `prevent_symptoms!` | Any intervention hook |
| `:symptom_protection_from` | `Float64` | — | Derived from the per-dose `:symptom_protection_time` entries and `:symptom_prevented_from` (the earliest) | When a dose is admitted or removed, or `prevent_symptoms!` is called; do not write it from an intervention, call `prevent_symptoms!` and read it through `symptoms_prevented_time` |
| `:coverage_declined[_<label>]` | `Bool` | `false` | `MassVaccination`, `GroupVaccination` | When a dose is offered and declined |
| `:infection_aborted_time` | `Float64` | — | Simulation, through `abort_infection!` (for example by `RingVaccination`'s `post_exposure_efficacy`) | Any intervention hook |
| `:_settled` | `Bool` | `false` | Simulation (action delivery) | Once a case's own round of action discovery has run; internal, read through `is_settled` |
| `:_intervention_actions` | `Dict` | `Dict()` | Any intervention using the action protocol | `action_draw!`; internal. Each intervention's own draws for this person, so a draw is made once and reread |
| `:reporting_time` | `Float64` | `Inf` | `Reporting` transition | `resolve_individual!` / after the simulation; never cancelled by an outcome |
| `:admitted` | `Bool` | `false` | `Hospitalisation` transition | `resolve_individual!`; reset to `false` by `censor_after_outcome!` if `:admission_time` falls after `:outcome_time` |
| `:admission_time` | `Float64` | `Inf` | `Hospitalisation` transition | `resolve_individual!`; reset to `Inf` by `censor_after_outcome!` if it falls after `:outcome_time` |
| `:trajectory` | `Function` | — | `within_host` attribute builder | Read through `trajectory_value`; a function of the days since infection returning the measured quantity (a load, a titre) |
| `:test_tested` | `Bool` | `false` | `Testing` transition | `resolve_individual!`; reset to `false` by `censor_after_outcome!` if `:test_time` falls after `:outcome_time` |
| `:test_time` | `Float64` | `Inf` | `Testing` transition | `resolve_individual!`, `Isolation` with `AfterPositiveTest`; reset to `Inf` by `censor_after_outcome!` if it falls after `:outcome_time` |
| `:test_value` | `Float64` | `NaN` | `Testing` transition | `resolve_individual!` |
| `:test_result` | `Bool` | `false` | `Testing` transition | `resolve_individual!`, `Isolation` with `AfterPositiveTest`; the four `:test_*` keys apply to the default `name = :test`, while a test called `:pcr` writes `:pcr_tested`, `:pcr_time`, `:pcr_value` and `:pcr_result` instead |
| `:death_candidate_time` | `Float64` | `Inf` | `Death` transition | `resolve_individual!` |
| `:recovery_candidate_time` | `Float64` | `Inf` | `Recovery` transition | `resolve_individual!` |
| `:outcome` | `Symbol` | — | Any terminal transition (`Death`, `Recovery`, `Transition(...; terminal = true)`, your own) | `resolve_individual!` (terminal) |
| `:outcome_time` | `Float64` | — | Any terminal transition (`Death`, `Recovery`, `Transition(...; terminal = true)`, your own) | `resolve_individual!` (terminal) |
| `:outcome_ends_course` | `Bool` | — | The winning terminal transition | Set with `:outcome` from [`EpiBranch.ends_clinical_course`](@ref); only when it is `true` does `censor_after_outcome!` run on the other steps |
| `:reported` | `Bool` | `false` | `Reporting` transition | `resolve_individual!` / after the simulation; never cancelled by an outcome |
| `:cluster_theta` | `Float64` | — | `ClusterMixed` | First read in a simulation |
| `:vaccine_acceptance` | `Float64` | — | `vaccine_acceptance` | Creation (default key; can be changed) |
| `:infectious_time` | `Float64` | `Inf` | `Transition(:infectious, …)` | `resolve_individual!` |
| `:recovered` | `Bool` | `false` | `Recovery` | `initialise_individual!`; `Recovery` sets it to `true` when it wins the terminal outcome. Overwrites a user `Transition(:recovered, …)` value |
| `:recovered_time` | `Float64` | `Inf` | `Transition(:recovered, …)`, `Recovery` | `resolve_individual!` (`Transition`); `Recovery` resets it on initialisation and writes the outcome time when it wins. Overwrites a user `Transition(:recovered, …)` value |
| `:died` | `Bool` | `false` | `Death` | `initialise_individual!`; `Death` sets it to `true` when it wins the terminal outcome. Overwrites a user `Transition(:died, …)` value |
| `:died_time` | `Float64` | `Inf` | `Death` | `initialise_individual!` resets it, and `Death` writes the outcome time when it wins. Overwrites a user `Transition(:died, …)` value |
| `:susceptible_again_time` | `Float64` | `Inf` | `Transition(:susceptible_again, …)` | `resolve_individual!` |
| `:_exclusive_draw#N` | `Float64` | — | `exclusive_probabilities` | `resolve_individual!`; internal. The uniform draw a group of mutually exclusive outcomes shares, under a key unique to that call of `exclusive_probabilities` |

## Naming your own keys

Built-in keys use short names like `:isolated`, `:traced` and `:age`, and these
are reserved. If you add keys from another package, start them with a short
tag for your package so they clash neither with built-in keys nor with those of
other packages.

A key an intervention keeps purely for its own records (where a value came
from, such as `Isolation`'s `:_isolation_handle`, which names the entry its own
isolation was recorded under) starts with an underscore, as
[`EpiBranch.action_cache`](@ref)'s `:_intervention_actions` does. The
underscored names in the table are reserved along with the others, so
a key of your own puts your package's tag after the underscore:
`:_mypkg_budget`, not `:_budget`. [`linelist`](@ref) drops every key starting
with an underscore. Any other key becomes a line-list column once a model part
writes it, whether or not the package expected it.

Values that belong to a whole run, such as an index an intervention builds once
and reuses, go in `state.scratch`, a `Dict` on the
[`SimulationState`](@ref) that the simulation never reads and discards with the
state. Its keys follow the same rule. Built-in interventions use a tuple whose
first element names what the entry holds, as `GroupVaccination` keeps each
group's members under `(:group_members, key)`, and a key added from another
package starts with that package's tag.
