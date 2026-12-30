# Extension reference

This page collects the details needed when writing interventions, transitions
and models of your own: the values the package keeps on each person, how the
continuous-time models treat risks, which interventions the infection
likelihoods can fit exactly, and the rules for custom clinical transitions and
intervention actions. The guides are [Extending EpiBranch](extending.md),
[Writing an intervention](writing-interventions.md) and [New transmission
structures](new-structures.md).

## Individual state and reserved keys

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

### Reserved keys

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

### Vaccination keys

The vaccination keys are named after the `dose_label`. The default label writes
plain `:vaccinated`, `:vaccination_time`, `:vaccine_efficacy` and
`:immunity_time` (and, for `RingVaccination`, `:post_exposure_efficacy`); any other label is appended, so `dose_label = :boost`
writes `:vaccinated_boost` and so on. Doses of a multi-dose schedule then do
not overwrite each other.

`:vaccine_draw` holds what the dose's effect drew for the person when the dose
was given (see [`AbstractVaccineEffect`](@ref)): for the built-in
[`VaccineEffect`](@ref), whether the vaccine protects them, their leaky and
infectiousness efficacies, the duration of their protection, their delay to immunity and their drawn
`disease_efficacy` entries. A dose recorded by a population characteristic
before the run, under `:vaccine_efficacy`, has its draw built at creation. With
`all_or_nothing_efficacy < 1`, whether the vaccine protects the person is drawn
first, and a person it does not protect has `0.0` for [`vaccine_efficacy`](@ref)
and no disease or post-exposure protection either; infectiousness protection applies to every vaccinated person. `:immunity_time` (the
vaccination time plus the effect's `immunity_delay`, a draw from
`delay_to_immunity` for the built-in effect) and `:post_exposure_efficacy` each
hold one draw taken at vaccination, from a parameter that may be a number, a
distribution or a function, so every exposure of a person is judged against the
same value. `:post_exposure_efficacy` is written only when the parameter is a
distribution or a function; a number is the same for everyone and is read from
the intervention.

`:immunity_time` is read by `competing_risk` whenever `delay_to_immunity` is a
distribution or a function: the stored time is then where the vaccine's risk
starts, so overwriting the key moves the start of the block.
`:disease_efficacy` is the vaccine's effect on the states of the progression.
The simulation applies it to the `probability` of each transition into a
named state (a [`Transition`](@ref) to that state, [`Hospitalisation`](@ref) for
`:admitted`, [`Death`](@ref) for `:died` and [`Reporting`](@ref) for
`:reported`) for a person immune when it starts. No transition reads it. A
step of your own gets the same by calling `transition_time` with its state as
`purpose`. The entries are read through the [`disease_efficacy`](@ref
disease_efficacy(::Individual, ::Symbol)) accessor.

### Infections ended early

`:infection_aborted_time` marks an infection that ended before symptom onset,
as a post-exposure dose of `RingVaccination` or an antiviral can end it. Any
intervention records it by calling [`EpiBranch.abort_infection!`](@ref), which
keeps the earliest time, and [`EpiBranch.infection_aborted_time`](@ref) reads
it. The person is still infected but transmits nothing from that time, for as
long as the key is present. There is no onset: `:onset_time` is `NaN` while
`:asymptomatic` stays `false`, so isolation, tracing and clinical transitions
that start from onset never happen.

The clinical course ends at the abort time. When transitions are worked out,
any transition that would take effect at or after that time, whatever its
`from`, is undone and the values it wrote are restored, so no
hospitalisation, death or `:outcome` follows. Transitions that take effect
earlier stand. The check reads the `_time` keys a transition writes, so it
covers a custom transition that records its time under a `_time` key, as the
built-in ones do.

On a branching process `trace_contacts!` and admitted actions run before a
contact's infection is decided, so an abort recorded there is set against the
contact's potential infection time. The key is removed and the onset restored
when the contact turns out not to have been infected before the abort: when it
was not infected at all or, on a model written against `generate_offspring` or
`contacts_of`, when it was infected by a later exposure at or after the abort
time. The key is therefore only present on an infected person whose infection
it ended. `RingVaccination` draws again each time a contact who already has the
dose is exposed: a person created in advance who escapes one exposure gets a
new draw for the exposure that later infects them. The infection time is final
by the time `on_infection_settled!` runs, and an abort recorded there needs no
such check.

### Isolation keys

Isolation is recorded under `:isolation_time`, with `:isolation_release_time`
for when it ends. `set_isolated!` requires that release as its `release_time`
keyword; a release of `Inf` means the isolation never ends. These two describe the removal in force, which
is what a detection reads. The full history, which a likelihood needs, is the
lists of stretches under `:_isolation_stretches` (perfect isolation) and
`:_removal_stretches` (the shared default key), because one pair of times cannot
record that a person was quarantined, released and later isolated again. Isolation
ends every window unless [`OnRoutes`](@ref) narrows it (see [Transmission routes](new-structures.md#Transmission-routes)), and respects leaky
isolation. `:isolated` in an `until` refers to a `Transition(:isolated, …)` in
the natural history. Set and undo isolation with `set_isolated!` and
`clear_isolated!`.

`:isolation_time` is when the case leaves transmission and
`:isolation_release_time` when it may resume; competing risks and
removal by interventions read these. Whether the isolation also counts as a
detection is a separate question, answered by `is_isolated`, which `OnIsolation`
tracing, group vaccination and the line list read. `Isolation` answers no for
an isolation at or after [`outcome_time`](@ref), since a self-report or trace
reaching a case that has already recovered or died describes a detection that
did not happen. It then sets `:_isolation_unrecorded` and keeps the removal.
The eligibility makes that decision through
[`EpiBranch.records_isolation`](@ref): define a method of it for a policy that
does record a late detection, such as a death found at burial.

### Tracing keys

Both kinds of model write the tracing keys through `trace_contacts!`, once per
case. The keys and their meanings are the same for both; see [Hooks by model](@ref).

`:tracers` lists every case whose trace reached a contact, in the order they
did. `:traced_by` is the one of them that reached it first, by the earliest
trace time (the first recorded on a tie). Code that wants a single tracer
reads that. On a tree each contact has one infector, so both name the person
who infected it.
`:trace_origin` names the case whose detection started the walk that reached
the contact, for the same trace as `:traced_by`.
`compute_trace_level!` runs a breadth-first search over `:tracers` from every
case that started tracing without being traced itself, after the simulation,
to set `:trace_level`: the smallest number of tracing steps from any of them,
which have level `0`. The level is exact on a tree and on a network with
cycles alike.

`:source_traced_by`, which [`SourceTracing`](@ref) sets, is the reverse: the
case whose own tracing found this person as its infector. It always names a
*later*-infected node, where `:traced_by` always names an earlier one. The two
use separate keys because merging them would break
`compute_trace_level!`'s assumption that `:tracers` only names earlier
tracers.
`SourceTracing` never writes `:traced_by`.

### Naming your own keys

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

### State times

A generic `Transition(:state; …)` writes the flag `:state` and the time
`:state_time` (that is, `Symbol(state, :_time)`). Infectiousness windows read
the same names: `from = :infectious` reads `:infectious_time`, and
`until = (:recovered,)` reads `:recovered_time`. The `_time` keys your
transitions write are therefore the names your windows refer to, and they must
match. `:infectious_time` and `:recovered_time` are the usual natural-history
pair; any other state you add a transition to records its own `<state>_time`
the same way.

Reinfection after waning immunity uses the same convention: a progression
listing `Transition(:susceptible_again, from = :recovered, delay = Exponential(180))`
writes `:susceptible_again_time`, which [`susceptible_again_time`](@ref) reads
and [`EpiBranch.HostImmunity`](@ref) checks. Storage is a separate matter:
[`Individual`](@ref)'s fields describe only the current infection episode, so
a contact offered as a target again (once `HostImmunity` lets the exposure
through) gets the closing episode archived onto `episodes` instead of
overwritten; see [`InfectionEpisode`](@ref). Every model over a fixed
population (network, household, homogeneous, mixing, and one written against
`contacts_of`) does this on its own the moment the `progression` reaches
`:susceptible_again`, with no change to how it names targets or contacts.

The engine finds that from [`EpiBranch.produced_states`](@ref), which gives the states a step produces: `(state,)` for a `Transition`, and `()` by default. A custom step that sets `:susceptible_again_time`, or that opens infectiousness by writing `:infectious_time`, declares it with a method, such as `EpiBranch.produced_states(::WaningImmunity) = (:susceptible_again,)`. Without the method the engine ignores the step.

## Continuous-time models: further details

These points concern the network, household, homogeneous and mixing models, which
simulate a fixed population in continuous time (see [Hooks by
model](@ref)).

- **Susceptibility and infectiousness.** These are fixed properties of the two
  people rather than events at a time, so the models build them into the
  timing of contacts: a multiplier `m` turns a pair's contact-interval survival
  `S(t)` into `S(t)^m`, and the rate of introductions from outside is scaled
  the same way. A multiplier of 0 never transmits and draws nothing. A fixed
  proportional effect can use these per-person values, or an adjusted
  contact-interval distribution, instead of a risk, which avoids drawing
  contacts only to block them.
- **Blocked contacts need an end to the infectious period.** After a contact is
  blocked, the next contact of the pair is drawn later in the same window,
  which needs the window's remaining cumulative rate to be finite. A model
  stops with an `ArgumentError` when the contact-interval survival is zero at
  the end of the window: an unbounded window with an exponential contact
  interval, or a bounded contact interval that ends inside the window. This
  happens even for a risk that might later let
  infection through, since the simulation cannot tell from a risk function
  whether contacts will ever stop. Give the infectious or introduction window a
  finite end with nonzero contact-interval survival at that end, or express a
  fixed protection through the per-person values or the contact interval. A
  `Dirac` contact interval has no contact after its single time and needs
  nothing more. Accuracy still depends on how the contact interval computes its
  survival: one computed as `1 - cdf` loses precision in the tail when the CDF
  rounds to one.
- **Introductions from outside.** On a model with an `IntroductionHazard`, an
  introduction is put to the risks acting on the person introduced: their
  susceptibility, a vaccine's protection, a risk of your own. Isolation and
  quarantine do not remove an outside source. An introduction has no infector,
  so the person introduced stands in for one; return `nothing` from your risk
  when `parent === contact` (the same person) if it reads properties an
  outside source cannot have.
- **Choosing routes.** [`EpiBranch.risk_applies`](@ref) chooses which routes an
  intervention's risk acts on. It receives the route window, or `nothing` for
  an introduction from outside. Its default `true` keeps vaccine protection on
  every route. Isolation and contact tracing reach every route, `OnRoutes` narrows an
  intervention to the routes it names, and `Scheduled` and
  `CapacityConstrained` pass the question on to the intervention they hold.
  An intervention of your own can choose any set of routes, for example only
  the routes of one name:

  ```julia
  EpiBranch.risk_applies(::MyLeakyQuarantine, route) =
      route !== nothing && route.name === :community
  ```

  A branching process asks the same of each infectiousness window; a model written against `generate_offspring`
  or `contacts_of` applies every risk to every contact. Risks from the model
  itself and per-person multipliers apply on every route.
- **Permanent blocks.** [`EpiBranch.standing_block`](@ref) tells a
  continuous-time model that a certain block of yours, once in force for a
  pair, never ends, so it can stop proposing contacts for that pair instead of
  drawing again towards an answer it already has. The `Risk` you return cannot
  say this, because `competing_risk` reads the current state: a block that is
  certain at one proposal may have ended by the next, and both cases return
  the same numbers. Declare it only when the block is permanent. A window with
  no end needs the declaration for the simulation to finish, and without it a
  certain block raises an `ArgumentError` instead of quietly dropping
  transmission that could still happen.

  ```julia
  EpiBranch.standing_block(::MyClosedWard) = true
  ```

  A wrapper of your own that can lift a block, such as a seasonal closure
  subtyping [`EpiBranch.InterventionWrapper`](@ref), declares
  `EpiBranch.may_lapse(::MySeasonalClosure) = true`. Otherwise it inherits
  `standing_block` from the intervention it wraps, and the race may stop
  proposing contacts for a pair although the block will later lift.

  Dropping the pair leaves the infection outcome unchanged, and tracing and
  ring construction read who is in contact with whom, not these proposals. It
  does lose the later contact *events* on that pair: an output counting them
  (exposures a vaccine averted, say, or effort spent on contacts who were not
  infected) needs the draws that would otherwise be skipped. See [Recording
  every contact event](@ref).

- **Contacts that never happened.** [`EpiBranch.prevents_contact`](@ref) says
  whether an infection your risk blocks was a contact at all. A mask or a
  partly effective vaccine stops the infection while people still meet, so
  the blocked contact stays in the outbreak: [`contacts`](@ref) lists it and
  tracing can reach it. A ward closure or isolation in hospital stops the
  meeting itself, so there is no contact to list or trace. The default,
  `false`, keeps the contact; declare `true` for a measure that stops the meeting.

  ```julia
  EpiBranch.prevents_contact(::MyClosedWard) = true
  ```

  The branching process and a model written against `contacts_of` take such a
  contact back out of the infector's contacts, and a model over a fixed
  population does not offer it to a [`ContactRecorder`](@ref). Where several
  sources block the same contact, it is dropped if any of those that prevent
  contact blocks it, whichever is first in the stack. A contact that falls
  after an infector's isolation is dropped before tracing reaches it; a
  block that is only a probability, or that starts later, is decided when the
  race reaches the contact, so tracing may already have followed up a contact
  that is then dropped. The built-in [`Isolation`](@ref) and
  [`Quarantine`](@ref) default to `true` and take `prevents_contact` as a
  keyword, so `Isolation(...; prevents_contact = false)` is isolation at home.

### Recording every contact event

A continuous-time model stops proposing contacts for a pair once a
[`EpiBranch.standing_block`](@ref) has settled it for good. The transmission
outcome is unchanged and the two people stay in each other's contacts for
tracing and ring construction. The later contact *events* between them are
lost, though, and an output built to count them needs those draws back.

A [`ContactRecorder`](@ref), passed as the `recorder` of a `ModelSpec`, does
this, through one method:
[`records_contacts`](@ref EpiBranch.records_contacts)`(recorder, parent, contact, state, t)`
says whether the recorder wants the simulation to keep drawing this pair after
a *permanent* block. It is asked about every proposal a risk blocks, not only
ones certain to recur, with `t` the time of that proposal, so a recorder can
log each one; only its answer for a proposal whose block is permanent decides
whether that pair's draws continue. The default [`NoContactRecorder`](@ref)
answers `false` for every pair, so a model with no recorder drops a
permanently-blocked pair at no extra cost.

To get just the missing rows in [`contacts`](@ref) — a household member or
network neighbour exposed but uninfected — attach the built-in
[`ExposedContactRecorder`](@ref) instead of writing your own.

A sketch of a recorder that wants the whole stream of blocked proposals on a
permanently-blocked pair, not just the one that would end it:

```julia
struct CountingRecorder <: ContactRecorder
    events::Vector{NTuple{3, Float64}}  # (parent_id, contact_id, t)
end
CountingRecorder() = CountingRecorder(NTuple{3, Float64}[])

function EpiBranch.records_contacts(r::CountingRecorder, parent, contact, state, t)
    push!(r.events, (parent.id, contact.id, t))
    return true
end
```

Usage: `rec = CountingRecorder()`, then
`ModelSpec(HouseholdProcess(...); recorder = rec)`. Every blocked proposal is
logged, and answering `true` for a permanent block keeps the simulation
drawing that pair, so `rec.events` ends up with every contact event of every
such pair.

Answering `true` for a permanent block restricts which models can run: drawing
again puts the pair back under the rule for blocked contacts above, so a model
whose window never ends is refused, as if the block had never been declared
permanent.

## Likelihood compatibility

The network and household infection likelihoods condition on infection times,
the start and end of each infectious period, which cases were index cases, and
the contact structure, and sum over the possible infectors. They do not include
the probability of the clinical timeline, of who received an intervention, of
population characteristics or of observation. [`progression_loglik`](@ref)
gives the clinical-timeline term separately; the others have no likelihood
function in the package.

`loglikelihood(data, spec)` refuses a model part unless it is declared
compatible with these likelihoods. The built-in parts declare:

| Model part | Fitted exactly by the infection likelihood |
|---|---|
| `clinical_presentation`, no population characteristics | yes |
| Other population characteristics (`demographics`, `groups`, `transmission_traits`, `vaccine_acceptance`, and your own functions) | no, unless declared |
| `Transition`, `Reporting`, `Hospitalisation`, `Recovery`, `Death` | yes |
| `Testing` | the infection likelihood yes; `progression_loglik` has no term for `Testing` |
| `Isolation` | yes, complete or leaky |
| `ContactTracing` with `Quarantine`, `FlagOnly` or `RecordOnly` | yes |
| `MassVaccination`, `GroupVaccination` | only with the default `dose_label` and a fixed (numeric) `leaky_efficacy`. An `infectiousness_efficacy` is taken only as a number |
| `RingVaccination` | only with the default `dose_label`, a fixed (numeric) `leaky_efficacy`, and no `post_exposure_efficacy`. An `infectiousness_efficacy` is taken only as a number |
| `Scheduled`, `CapacityConstrained` | as the intervention they hold |
| Interventions and transitions of your own | no, unless declared |

Removal from transmission, whether complete or only a reduction such as leaky
isolation, is represented by the recorded removal stretches; see [Removals
that only reduce transmission](@ref) below for the fraction a leaky one
blocks. A susceptibility multiplier is declared through
`susceptibility_components` (below); other effects on the rate of infection
are not recorded in the infection data.

A part of your own that only changes the infectious period can declare itself
compatible:

```julia
EpiBranch.infection_likelihood_compatible(::MyWindowRemoval) = true
```

Its `infectious_removal_time` method must describe the removal used in
simulation. The same declaration is available for custom clinical transitions
and for population characteristics written as types. Unknown population
characteristic functions are refused, to be safe. Declaring compatibility
promises that the part's only effects on the rate of infection are those the
recorded infectious periods represent; the package does not inspect what your
functions do.

For other effects, extract the infection data and call
`pairwise_surv_loglik(effective_kernel, data; external_hazard)` directly. The
contact-interval distribution you pass must represent the full rate of
transmission between each pair, including any per-person or intervention
effects, and the external hazard must represent introductions from outside.
This route can still be differentiated with respect to the kernel's
parameters. Extracting the data does not check that a bare contact interval
reproduces the full model.

### Susceptibility effects

A part that changes how susceptible a person is, such as a vaccination, enters
the likelihood through [`EpiBranch.susceptibility_components`](@ref). It is
asked about each susceptible person, given as a [`LayerHost`](@ref) that reads
the infection data's `host_times`, and returns `nothing` when it leaves that
person's rate of infection unchanged. Otherwise it returns `weight => modifier`
pairs, each modifier an [`EpiBranch.HazardScaling`](@ref) that multiplies every
rate of infection the person faces by a factor from a given time on, or
`nothing` for no change. The person's contribution to the likelihood is the
mixture over these components, with the escape from all of their possible
infectors inside each one. A property drawn once per person and never observed,
such as whether the vaccine protects a vaccinee, then applies to all of that person's
exposures together.

`VaccineEffect` gives the components of a protected person: a hazard scaling
from their immunity time, with their leaky efficacy and the duration of their
protection each over its law (a number is one value, a discrete law a component
for each value, and a continuous law is integrated over by quadrature, which
ForwardDiff can differentiate). With `all_or_nothing_efficacy < 1` each weight is
multiplied by that share and a component `1 - all_or_nothing_efficacy => nothing`
is added. `all_or_nothing_efficacy = e` with `leaky_efficacy = 1` is then an
all-or-nothing vaccine. A function has no law to integrate, so the likelihood
refuses it and says to pass a `Distribution`. Every
`AbstractVaccination` answers with its effect's components, and an effect of your
own with a method for its type (see [A custom vaccine effect](@ref)). An intervention of your
own declares its effect the same way, next to the `competing_risk` that applies
it in simulation, and names the per-person times it reads with
[`EpiBranch.susceptibility_host_times`](@ref):

```julia
struct Prophylaxis <: EpiBranch.AbstractIntervention
    reduction::Float64
end

function EpiBranch.susceptibility_components(p::Prophylaxis, host)
    t = get(host.state, :prophylaxis_time, Inf)
    isfinite(t) || return nothing
    return (1 => EpiBranch.HazardScaling(t, 1 - p.reduction),)
end
EpiBranch.susceptibility_host_times(::Prophylaxis) = (:prophylaxis_time,)
EpiBranch.infection_likelihood_compatible(::Prophylaxis) = true
```

`infections` then records
`:prophylaxis_time` for every person, and `loglikelihood(data, spec)` evaluates
the effect. The same object, or any other effect, can be passed to
`pairwise_surv_loglik(kernel, data; susceptibility = effect)` directly, which
is how a candidate protection is evaluated when fitting.

### Removals that end and resume

A removal that takes a person out of transmission for a stretch and then lets
them back leaves them infectious on both sides of that stretch. The infectious
period has one end and cannot reopen, so such a removal leaves it alone and
blocks each contact over its own stretches instead, through `competing_risk`.
For the likelihood to agree with the simulation it has to remove the same
stretches from each pair's exposure, so it reads them from the infection data's
`host_times`.

Record each stretch with [`EpiBranch.record_removal!`](@ref EpiBranch.record_removal!)
and name the key you recorded it under with
[`EpiBranch.removal_gap_host_times`](@ref EpiBranch.removal_gap_host_times):

```julia
struct Shielding <: EpiBranch.AbstractIntervention
    duration::Float64
end
const SHIELDING_STRETCHES = :shielding_stretches

function EpiBranch.resolve_individual!(s::Shielding, ind, state)
    t = EpiBranch.onset_time(ind)
    isfinite(t) || return nothing
    EpiBranch.record_removal!(ind, t, t + s.duration; key = SHIELDING_STRETCHES)
    return nothing
end

function EpiBranch.competing_risk(::Shielding, parent, contact, state)
    stretches = EpiBranch.removal_stretches(parent, SHIELDING_STRETCHES)
    isempty(stretches) && return nothing
    return Tuple(
        EpiBranch.Risk(event_time = a, block_probability = 1.0, release_time = b)
            for (a, b) in stretches
    )
end

EpiBranch.removal_gap_host_times(::Shielding) = (SHIELDING_STRETCHES,)
EpiBranch.binding_release(::Shielding) = true
EpiBranch.infection_likelihood_compatible(::Shielding) = true
```

`infections` then records the key and merge
it with every other removal's stretches, and `loglikelihood(data, spec)` leaves
out exactly the days the simulation blocked.

`EpiBranch.binding_release` lets the continuous-time models read the release.
Leaving it out is unsafe where a pair's contact interval allows unboundedly
many contacts within the window, as a truncated generation interval does: one
part that has not declared it stops the simulation reading any release for
that pair, and a model that ran without this intervention then stops with an
error with it. Under an unbounded contact interval, leaving it out changes
nothing.

A removal that sometimes never lets its person back should also define
[`infectious_removal_time`](@ref EpiBranch.infectious_removal_time), returning
the start of such a removal as the built-in interventions do. Its default is
`Inf`, which leaves the infectious period ending with the natural history, and
the likelihood then ends the exposure at the start of the stretch, matching
what the simulation blocked. The continuous-time models read a `Risk`'s
`release_time` only from a part that declares `binding_release`, because
`competing_risk` reads the current state and a block that looks certain at one
proposal may have ended by the next. Recorded stretches are only ever added
to, so their releases are binding. A block that comes and goes with the state,
such as a ward that reopens, is not, and the simulation stops with an error
instead of ending a pair whose contacts could still transmit.

A release can still be revised once something that was not known when it was
recorded settles: [`EpiBranch.revise_removal!`](@ref EpiBranch.revise_removal!)
changes the release of the entry the handle
[`record_removal!`](@ref EpiBranch.record_removal!) returned names, shortening
or lengthening the stretch, and
[`EpiBranch.withdraw_removal!`](@ref EpiBranch.withdraw_removal!) undoes it
outright. `binding_release`'s promise still holds so long as the revision
happens before anything reads the old release, such as in
[`on_infection_settled!`](@ref EpiBranch.on_infection_settled!), called the
moment a case's own infection is fixed and before it has made any
transmissions of its own. [Releasing a quarantine early](@ref) works through
this for a quarantine a negative test can end sooner than its recorded
duration.

!!! warning "Name the key, or the likelihood stops with an error"
    A removal that declares `infection_likelihood_compatible` must name its key
    with `removal_gap_host_times`, or withdraw it on purpose with
    [`removal_gap_host_times_withdrawn`](@ref
    EpiBranch.removal_gap_host_times_withdrawn). `infections` throws for a key that any recorded stretch releases
    and that neither names, since that stretch would otherwise drop out of the
    infection layer with no sign that the fit now covers more exposure than
    the simulation gave it.

The one part for which naming no key is right is one that holds another
intervention and can withdraw its block partway through a recorded stretch: a
[`Scheduled`](@ref) that can end, through an `end_time` or a `start_after`
trigger that can lapse, does that, and declares the keys it withdraws through
`removal_gap_host_times_withdrawn` rather than leaving them silently unnamed.
`InterventionWrapper` already defines a default for that trait, withdrawing
whatever the intervention it holds would otherwise have named whenever the
wrapper itself names nothing, so a wrapper of your own that forwards nothing
need not repeat the declaration. `InterventionWrapper` also
narrows the infectious period to the first removal, but only when the
intervention it holds never releases anyone by itself. One that does, such as an
`Isolation` or `Quarantine` with a finite `duration`, stays a per-contact
competing risk, which checks the wrapper's on/off condition again at every
contact. That narrowing belongs to the wrapping type and is not passed to plain interventions, whose default
`infectious_removal_time` is `Inf`.

### Removals that only reduce transmission

A removal that only reduces transmission rather than stopping it, such as
leaky isolation, blocks a fraction of the hazard over its stretches instead of
all of it. The same shape as `Shielding` above, but with a
`block_probability` of its own and a reduced, rather than certain, risk:

```julia
struct PartialShielding <: EpiBranch.AbstractIntervention
    duration::Float64
    block_probability::Float64
end
const PARTIAL_SHIELDING_STRETCHES = :partial_shielding_stretches

function EpiBranch.resolve_individual!(s::PartialShielding, ind, state)
    t = EpiBranch.onset_time(ind)
    isfinite(t) || return nothing
    EpiBranch.record_removal!(ind, t, t + s.duration; key = PARTIAL_SHIELDING_STRETCHES)
    return nothing
end

function EpiBranch.competing_risk(s::PartialShielding, parent, contact, state)
    stretches = EpiBranch.removal_stretches(parent, PARTIAL_SHIELDING_STRETCHES)
    isempty(stretches) && return nothing
    return Tuple(
        EpiBranch.Risk(event_time = a, block_probability = s.block_probability, release_time = b)
            for (a, b) in stretches
    )
end

EpiBranch.removal_gap_host_times(::PartialShielding) = (PARTIAL_SHIELDING_STRETCHES,)
EpiBranch.removal_block_probability(s::PartialShielding) = s.block_probability
EpiBranch.infection_likelihood_compatible(::PartialShielding) = true
```

Name the fraction with
[`EpiBranch.removal_block_probability`](@ref EpiBranch.removal_block_probability),
`1` by default for a removal that stops transmission outright. The likelihood
then scales the hazard over the recorded stretch by this fraction instead of
excluding it, and the hazard of an infection that falls inside one picks up
the log of the fraction that got through, rather than ruling that infector out
as a complete removal's stretch does. `household_offspring` weights each
recorded stretch by the same fraction when it works out a case's
community-infectious person-time, so a leaky removal only partly cuts that
time. Two components recording a leaky removal under the same key must agree
on this fraction; give each its own key otherwise, as `Isolation` does
(`:_leaky_removal_stretches`, apart from the perfect `:_isolation_stretches`
and the shared `:_removal_stretches`).

## Custom clinical transitions: further details

These details concern clinical transitions written outside the package;
[Custom clinical transitions](@ref) shows how to write one.

### Reusing clinical event sampling

A custom clinical transition can call `EpiBranch.transition_time` after reading
the event it starts from. The function checks that the starting time is
finite, evaluates the probability and samples the delay, and returns `nothing`
when the event does not happen (a sketch; `FollowupVisit` is a subtype of
`AbstractClinicalTransition` with `delay` and `probability` fields):

```julia
function EpiBranch.resolve_individual!(visit::FollowupVisit, ind, state)
    time = EpiBranch.transition_time(state.rng, ind, ind.infection_time,
        visit.delay; probability = visit.probability)
    time === nothing || (ind.state[:followup_time] = time)
    return nothing
end
```

`FollowupVisit` writes its own keys and can define `initialise_individual!` to
give them defaults. A terminal transition also defines `is_terminal` and
`terminal_event`, so it takes part in deciding which terminal event comes
first.

A probability you supply always uses one random draw, even when it is zero or
one. Leave out `probability` for an event that always happens, as `Recovery`
does, to avoid that draw. A missing starting event uses no draws. `Transition`
sets its flag before calling its delay function; `Reporting` and
`Hospitalisation` set theirs afterwards.

### The likelihood of a custom transition

To let [`progression_loglik`](@ref) evaluate `FollowupVisit`, add a
[`EpiBranch.transition_loglik`](@ref) method that reads back the same keys: the
log-density of the delay if the event happened, the log-probability of whether
it happened either way, and `0.0` when the starting event never happened. See
the `AntiviralTreatment` example in [A transition that does not end the
case](@ref).

Two cases need more than reading the keys back, and
[`EpiBranch.transition_term`](@ref) handles both: call it for the probability
term instead of reading `probability` yourself, then add the delay density.

The first is an infection ended early. A post-exposure dose undoes every
transition that would have taken effect at or after
[`infection_aborted_time`](@ref EpiBranch.infection_aborted_time), restoring its
flag and clearing its time, which looks the same as a transition that did not
happen. Read that way, a transition with probability one would give `-Inf`, so
it is instead treated as censored at the abort: the probability that it would
have happened no earlier than the abort,
`log1p(-p * cdf(delay, aborted - anchor))`, or `logccdf` when `p` is 1. This
applies in particular to a transition timed from before onset, since an
infection ended early has no onset to time from.

A transition that does not end the case is cut off by the case's outcome in the
same way: [`EpiBranch.censor_after_outcome!`](@ref) undoes an event drawn after
an outcome that ends the clinical course ([`EpiBranch.ends_clinical_course`](@ref),
`Death` by default). Such a transition passes
`censor = min(infection_aborted_time(ind), outcome_time(ind))` to
`transition_term`, so the term is censored at whichever came first.

The second is a probability from [`exclusive_probabilities`](@ref). Its
alternatives share one draw, so each returns the 0 or 1 that draw produced,
while the likelihood needs the probability of the alternative the draw chose.

### Terminal transitions and the end of transmission

A terminal transition also defines [`EpiBranch.terminal_target`](@ref): the
state it writes, known without a person (unlike `terminal_event`, which needs
one to work out the *time*). EpiBranch warns when a progression can reach a
terminal state that no infectious window ends at, so that a case who dies or is
lost to follow-up does not go on infecting people. The check runs for a
fixed-size population, for every `RouteWindow`, and for the network and
household models, and it reads `terminal_target` to know the state exists. A
terminal transition without it is skipped by the check without a warning, so a
case reaching its state keeps transmitting for the rest of the run. `Death` and
`Recovery` define it, as does this terminal transition written outside the
package, for loss to follow-up timed from infection (the version in [Competing clinical
outcomes](@ref) is timed from onset):

```@example reference
using EpiBranch
using Distributions
using StableRNGs

struct LostToFollowUp <: AbstractClinicalTransition
    probability::Float64
    delay::Float64
end
EpiBranch.is_terminal(::LostToFollowUp) = true
EpiBranch.terminal_target(::LostToFollowUp) = :lost
function EpiBranch.resolve_individual!(t::LostToFollowUp, ind, state)
    time = EpiBranch.transition_time(
        state.rng, ind, ind.infection_time, t.delay; probability = t.probability
    )
    time === nothing || (ind.state[:lost_time] = time)
    return nothing
end
function EpiBranch.terminal_event(::LostToFollowUp, individual)
    t = get(individual.state, :lost_time, Inf)
    return isfinite(t) ? (t, :lost) : nothing
end

lost_pool = HomogeneousProcess(;
    transmission_rate = 0.0, population_size = 20,
    until = (:recovered, :died, :isolated, :lost)
)
lost_model = ModelSpec(
    lost_pool;
    progression = [
        Transition(:recovered; from = :infection, delay = 10.0, terminal = true),
        LostToFollowUp(0.6, 5.0),
    ]
)
lost_state = simulate(lost_model; n_initial = 20, rng = StableRNG(7))
count(ind -> get(ind.state, :outcome, :none) == :lost, individuals(lost_state))
```

Each of the 20 cases is lost to follow-up on day 5 with probability 0.6, before
it would recover on day 10, so on average 12 of them end as `:lost`. Leaving `:lost` out of
`lost_pool`'s `until` would still run, with a warning that a case reaching
`:lost` never has its infectious period ended, as for `Death` and `Recovery`
when `until` leaves out `:died` or `:recovered`.

### Event dates for uninfected people

Line lists leave out event dates that depend on an infection that did not
happen. For an event that does not, such as an appointment, declare its
line-list column and that it does not need infection. `Val{:appointment_time}`
lets the method apply to that one key:

```julia
EpiBranch.event_time_metadata(::Val{:appointment_time}) =
    (column = :date_appointment, requires_infection = false)
```

The intervention writes the simulation time to `ind.state[:appointment_time]`.
A key whose stored value is not what the line list should show, such as one
that has to be read together with other state, defines
[`EpiBranch.reported_value`](@ref)`(::Val{key}, individual)` as well; the
isolation columns do.
`linelist(state; infected_only = false)` then includes the date for uninfected
people too. Missing and infinite times stay missing. The default line list,
of infected people only, still includes cases only.

Keys ending in `_time` that have no declaration are taken to need infection.
Other keys stay ordinary columns. The built-in tracing, vaccination and
immunity dates do not need infection; labelled doses use columns such as
`date_vaccination_booster` and `date_immunity_booster`. Isolation output keeps
quarantine dates when a provisional onset time was used during the simulation.

## Proposing, admitting and keeping actions

An intervention that proposes actions (see [Intervention actions](@ref))
defines `EpiBranch.intervention_actions(iv, state, candidates)` and returns
`EpiBranch.InterventionAction(individual, time, effect!)` values. Proposing
can add people beyond the input, as group vaccination does when it finds every
member of a group in which a case was found. Every model calls it once each
case settles, for every intervention with a method of it, with the people
`EpiBranch.action_candidates` chooses as candidates: by default the case and
the contacts it can still reach. An intervention that chooses its own, such as
everyone in the run not yet infected, writes a method of
`action_candidates`. The actions `intervention_actions` returns go through the
schedule and capacity limits, which decide admission on the current
simulation clock.

`effect!(individual, time, state)` runs once an admitted action's `time`
arrives, against the state as it then stands: immediately, outside a
continuous-time race, or on the race's own event queue within one, rather
than against the state as it stood at admission. It may return a vector of
further `InterventionAction`s in place of `nothing`, admitted through the same
funnel the first one was, so an effect can schedule what follows from it:
releasing a bed once a stay ends, or renewing an offer after a delay. A
proposal must not record anything; only an admitted action may.
`InterventionAction(individual, time, effect!; claim! = nothing)` takes a
second callable for that, run once, at admission, on whichever clock
admission falls on, for bookkeeping a later proposal needs straight away
rather than waiting until a deferred `effect!` finally runs. Ring and group
vaccination use it: `claim!` records the dose, and a later trigger then finds
an existing one to revise.

`Scheduled` checks the proposed action time before delivery. A condition
function sees that time as `state.max_infection_time`, with the current case
count and generation. `CapacityConstrained` checks the same proposed time
against the budget of the period it falls in, whatever the clock of the case
proposing it. Both orders of the two follow these rules. The budget counts
doses by the day they are actually given, not by when they were admitted. An
intervention using a resource of your own defines
`capacity_key` and `capacity_time_key` and sets the resource flag only after
successful delivery. An action on a person who already has that flag passes
the capacity check without another charge, though the schedule still applies.
Ring vaccination uses this for protection from an existing dose at a new
exposure, with the current simulation time as its action time.

By default every recipient draws on one budget. A budget per group, such as
one per district or treatment centre, needs no method of yours:
`PerGroup` as `budget_per_period` (or as the `capacity` of `HeldCapacity`)
splits the budget by the group of each person in the population of the model.
Each group has its own budget, checked independently, with the same `period`
and `unused_budget`.

A model that keeps counts of cases by type or compartments by mixing group has
no individual to offer an intervention to. It applies an intervention only if
`EpiBranch.gives_group_doses(iv)` is `true`, and the facts of its dose are
methods of its own type: `EpiBranch.dose_group_key` (the groups it doses) and
`EpiBranch.dose_efficacy`, which have no default, and
`EpiBranch.dose_coverage`, `EpiBranch.dose_delay`,
`EpiBranch.dose_delay_to_immunity` and `EpiBranch.dose_waning`, which default to
a leaky dose given in full at the trigger, with no delay to immunity and no
waning. With the default, `false`, every such model refuses the intervention,
and [`simulate`](@ref) on a model containing it runs an individual simulation;
see [Interventions with budgets and schedules](@ref).

Recorded protection follows its effect date even when the delivery schedule is
no longer active. Vaccination declares this with
`EpiBranch.persistent_competing_risks(iv) = true`. An intervention of your own
can use the same method when its `competing_risk` reads recorded effects and
returns `nothing` before delivery. The default is `false`, for risks that apply
only while the scheduled policy is active. `Scheduled` and
`CapacityConstrained` pass this declaration on from the intervention they hold.

`ContactTracing` follows up a contact this same way. `trace_contacts!` records
who was reached and from when directly, because ring growth and later
eligibility checks need that before any action is admitted, then proposes the
follow-up itself (a quarantine's removal, or a plain flag) as an
`InterventionAction` dated at the trace time. A `CapacityConstrained` wrapper
rations that action exactly as it rations a dose, through `capacity_key` and
`capacity_time_key` defined on the `TraceAction` the policy holds
(`Quarantine` defines them; `FlagOnly` and `RecordOnly`, which remove nobody, do not). A
trace with no arrival time (`Inf`) has nothing to ration and applies directly.

`CapacityConstrained` keeps count of who has used a resource as uses are
admitted, rather than reading every person on every call. A use made outside
an action it admitted, by a tracer of your own applying a `TraceAction`
directly, say, is reported to it with
`EpiBranch.record_capacity_use!(action, person, state)` once the flag is set.
A dose recorded with `record_dose!` and a trace applied by the built-in
tracers report themselves.

`Isolation` instead writes its effect straight into `resolve_individual!`. A
`CapacityConstrained` wrapping it therefore has nothing to admit: it checks
the budget itself, right after `resolve_individual!` runs, through
`intervention_time` and `reset!`, the same seam `Scheduled` already uses for
an intervention with no actions of its own.

Use `EpiBranch.action_draw!(sample, individual, key)` to keep a delay or
acceptance draw when the same action is proposed again. Keys identify an action
or visit, so distinct visits need distinct keys. Ring and group delivery store
these draws per policy and person. A refused admission may be considered again
when it is proposed again, but is not queued. An earlier trigger can bring
forward an action not yet admitted, using the same delay. Admission fixes the
recorded date and effect draws, and later triggers do not change completed
actions, with one exception below: a group dose for a person whose infection
is not yet final moves to a trigger found later that turns out to be earlier
than the one the dose was first given from. Dose
prerequisites are checked against the proposed date before admission.

For example, draw one visit time and reuse it if admission is attempted again:

```@example cached_visit
using EpiBranch, Distributions, Random

person = Individual(id = 1)
rng = Xoshiro(42)
draw_time() = rand(rng, Uniform(9.0, 11.0))
first_time = EpiBranch.action_draw!(draw_time, person, :clinic_visit)
next_time = EpiBranch.action_draw!(draw_time, person, :clinic_visit)
first_time == next_time
```

The result is `true`: the second call uses the stored draw. Give a new visit a
different key, and keep the same key when the same visit is proposed again.

Actions run in one of two ways. By default they run after a newly final case
is traced, are offered to the people `action_candidates` chooses, and must
work without the infection time of a contact whose infection is not yet
final. That narrowing needs a model that names contacts
(`EpiBranch.supplies_contacts(model) = true`), unless the intervention
declares `EpiBranch.needs_contacts(iv) = false`, as group delivery does,
since it finds a case's group through its `group_key` rather than through a
contact; ring delivery, which does need contacts, supports an eligibility
window with no end. An intervention that needs contacts is not offered to a
model with its own simulation loop that names none.
`EpiBranch.acts_on_population(iv) = true` opts in to the other way instead:
actions run once, before any case settles, for every member, and for each
contact a branching process creates, needing nothing about who infected whom.
Mass vaccination declares this, which lets it reach every model, including
`HomogeneousProcess` and `MixingProcess`. Scheduling and capacity work the
same either way.
On a household model a capacity limit puts every household on one shared
clock, so a budget with a finite `period` is counted in calendar order across
households.

On continuous-time models, admission affects people whose infection is not yet
final and the current case. Earlier cases and their clinical outcomes are not
revised. An action dated before the current simulation time has expired and is
skipped. Selection and delay functions must use only information available
when the action is proposed. Protection still uses the risks at the time of
each proposal and the recorded delivery and immunity dates.

Cases become final in order of infection, not in order of eligibility, so a
case can be found eligible earlier than the case that infected it: a secondary
case confirmed by a laboratory before its infector, or the first case in a
group that is never confirmed. Group vaccination's trigger for a person whose
infection is not yet final therefore moves earlier whenever a later search
finds an earlier one, keeping the dose at the group's true earliest trigger
instead of the first one found. The dose of a person whose infection is final,
and a dose another vaccination gave, keep their date. Ring vaccination moves
the same way: a contact's trace can be found earlier from a second infector
whose own isolation came first, so its dose moves to the earliest trace
found rather than staying at the first.

`EpiBranch.may_revise(iv, prior_trigger, new_trigger)` decides
whether a dose already admitted under `prior_trigger` may move earlier to
`new_trigger`. The default is `false` (an admitted dose keeps its date), and
group and ring vaccination define it to allow a genuine improvement. An
intervention of your own wanting the same behaviour defines this method for
its type.

A vaccination of your own proposes a revision with
`EpiBranch.revisable_dose_action(v, ind, trigger, time)`, which records a
first dose and moves an existing one. The move follows
`EpiBranch.may_move_dose(v, recorded_time, new_time)`, which is `true` by
default, so the dose goes to the new date whether earlier or later. Group and
ring vaccination define it to move a dose only earlier.
`EpiBranch.is_settled(state, ind)` says whether a person's infection is final
for this run: `true` once a continuous-time model has finished its own round of
proposals for `ind`, and `false` for a person whose infection is not yet final
(and for the case being made final, during its own round). A trace that reaches
a settled person later is passed on through `EpiBranch.on_late_trace!`, which
can still move what an intervention did to them.

## Rules as types with parameters

Offspring functions take `(rng, individual)` or `(rng, individual, state)`.
When both methods exist, the simulation uses the one with `state`. A generation
time function takes the individual and returns a distribution. These can be
types with parameters as well as functions:

```julia
struct OffspringRate
    mean::Float64
end
(rule::OffspringRate)(rng, ind) = rand(rng, Poisson(rule.mean))

struct ContactInterval
    mean::Float64
end
(rule::ContactInterval)(ind) = Exponential(rule.mean)

process = BranchingProcess(OffspringRate(0.6), ContactInterval(2.0))
simulate(process; rng = Xoshiro(42))
```

The multi-type constructor that takes a contact matrix also accepts such a type
as its distribution family. Distributions and offspring specifications with
their own `draw_offspring` method are used as they are. Closed-form results need an
offspring distribution with the corresponding analytical methods; a rule that
works for simulation has no closed form.

## A model that runs on counts

`simulate` runs a model as daily counts, without simulating each person, when `EpiBranch.count_rule(model)` returns a rule rather than `nothing`; the default method returns `nothing`. [`BranchingProcess`](@ref) and [`ModelSpec`](@ref) define it. A transmission model of your own gets the count-level path by adding a method for its type. The conditions on a model and on the run are in [Simulating daily counts without individuals](count-simulation.md).

The rule is one of:

- [`CountRule`](@ref EpiBranch.CountRule)`(R, ν, g)`: a cohort infected on one day infects `Poisson(Λ R(t) g[lag])` people on day `t`, where `Λ` is the total infectiousness of the cohort, the sum of its members' infectiousnesses drawn from `ν` (a distribution of mean one, or a gamma shape `k`), `R` is a function of the day and `g` is the generation time on the daily lags;
- [`OffspringCountRule`](@ref EpiBranch.OffspringCountRule)`(law, g)`: each member draws its number of offspring from a discrete `law` that is not a Poisson mixture. Each offspring falls on lag `l` with probability `g[l]`;
- [`CountRules`](@ref EpiBranch.CountRules)`(channels, allocation)`: a matrix of the two rules above, one for each window and type, together with the allocation of infections from each channel to each type.

```julia
struct SeasonalProcess <: TransmissionModel
    R::Float64
    generation_time::DiscreteNonParametric
end

EpiBranch.count_rule(m::SeasonalProcess) =
    EpiBranch.CountRule(t -> m.R * (1 + 0.2 * sin(2π * t / 365)), Inf, probs(m.generation_time))
```

The rule applies only to a run that meets the count-path conditions. Any other run simulates individuals, which requires `generate_offspring` or `contacts_of` for the model. With `gt` a discrete generation time and the default `max_generations`, `simulate(SeasonalProcess(1.5, gt); max_time = 30)` simulates individuals and throws because `SeasonalProcess` defines neither. Setting `max_generations = nothing` takes the count path:

```julia
state = simulate(SeasonalProcess(1.5, gt); max_time = 30, max_generations = nothing)
```

Return `nothing` for a model, or a configuration of one, in which individuals feed back on transmission: it is then simulated as individuals. A wrapper that adds layers, as `ModelSpec` does, returns `nothing` unless each layer leaves the rule exact.

## Common random numbers

A draw that belongs to one person, or one pair of them, should come from
`EpiBranch.stream(rng, id, purpose)` rather than `rng` directly: `id` is a
person's `id`, or `(a, b)` for an ordered pair, and `purpose` is a tag telling
apart the different things drawn for that `id`, such as `:delay` and
`:acceptance`. When more than one intervention instance can draw for the same
`id` under the same tag — two doses of the same vaccination type, say, or a
group and a mass campaign both offering `:acceptance` — include the
intervention itself in the tag, as `(iv, :acceptance)`: each instance then
keeps its own place in the stream regardless of what the others draw. For an
ordinary `AbstractRNG`, `stream` returns `rng` itself, so nothing about an
existing model or intervention changes by taking part. Under
[`CommonRandomNumbers`](@ref), it instead returns a generator kept just for
that `(id, purpose)`, which keeps its value however many unrelated draws
happen elsewhere in the run. Two scenarios built from the same seed can then
share every draw up to the point one of them changes what happens to a
particular person or pair, and only differ in what follows from that change.

A draw that does not belong to one person or pair, such as an offspring count
or which node a community hazard reaches first, reads `rng` directly as
before.

## A calendar of your own

A `calendar` can be any type with a [`calendar_multiplier`](@ref EpiBranch.calendar_multiplier) method, which gives the multiplier on a day.
One that declares itself smooth through [`calendar_shape`](@ref EpiBranch.calendar_shape) is integrated by quadrature instead of segment by segment, as `Seasonal` is.
This schedule has two peaks a year instead of one:

```math
\text{multiplier on day } t = 1 + \text{amplitude} \cos\left(4\pi \frac{t - \text{first\_peak}}{365}\right)
```

```julia
struct TwoPeakSeasonal{T <: Real}
    amplitude::T
    first_peak::Float64
end
function EpiBranch.calendar_multiplier(s::TwoPeakSeasonal, t)
    return 1 + s.amplitude * cos(4π * (t - s.first_peak) / 365)
end
EpiBranch.calendar_shape(::TwoPeakSeasonal) = EpiBranch.SmoothCalendar()
```

With a unit-rate profile, `Exponential(1.0)`, the multiplier is the pair's hazard on the calendar, so any calendar-time hazard can be written as a schedule.
The schedule then goes in `PairKernel(context -> Exponential(1.0); calendar = TwoPeakSeasonal(0.5, 30.0))`, as in [Covariates and time-varying transmission](covariate-transmission.md).

## All extension points

| To add | You write | Used |
|---|---|---|
| An intervention | A type `<: AbstractIntervention` and hook methods | Once per case, and per infector–contact pair for `competing_risk` |
| Preventing symptoms | `EpiBranch.prevent_symptoms!(ind, from)` from an intervention hook | In that hook |
| Ending an infection early | `EpiBranch.abort_infection!(ind, time)` from an intervention hook | In that hook |
| A vaccination | A type `<: AbstractVaccination` holding a `VaccineEffect` or an effect of your own, with `vaccine_effect` and `intervention_actions` | Once per case |
| A vaccine effect | A type `<: AbstractVaccineEffect` with `EpiBranch.draw_protection` and `EpiBranch.blocked_probability`; `EpiBranch.immunity_delay` and `EpiBranch.disease_protection` if the defaults do not fit; `EpiBranch.susceptibility_components` to fit it | When a dose is recorded (the draw), and at each exposure of a vaccinated person (the block) |
| A start date for an intervention | `Scheduled(iv; start_time = ...)`, with `intervention_time` and `reset!` for `iv` | After each hook |
| A wrapper that restricts tracing | A type `<: EpiBranch.InterventionWrapper` with both `EpiBranch.trace_contacts!(w, state, infector, contacts)` and `EpiBranch.trace_contacts!(w, state, infector, contacts, not_before)`, passing on the contacts it accepts. The race calls the five-argument form, so a wrapper that defines only the four-argument one does not restrict tracing. Without them, a wrapper forwards both to the intervention it wraps | Once per case, as the case is settled |
| A wrapper that restricts the actions admitted | A type `<: EpiBranch.InterventionWrapper` with `EpiBranch.admit_actions!(w, state, actions, admitter = w)`, passing the actions it accepts to `EpiBranch.admit_actions!(wrapped_intervention(w), state, accepted, admitter)`. Without it, a wrapper passes every action through to the intervention it wraps and keeps the schedule or budget inside it | When actions are admitted |
| A trace action | A type `<: EpiBranch.TraceAction` with `EpiBranch.apply_trace!`; `EpiBranch.removes_source(::MyAction) = false` if it removes nobody, for `SourceTracing` | Per traced contact |
| An isolation trigger | A type `<: IsolationTrigger` with `EpiBranch.isolation_reference_time`; `EpiBranch.required_fields` for the case fields it reads and `EpiBranch.required_transitions` for the steps of the progression that write them | Per case, when the isolation time is drawn |
| An intervention that removes symptom onsets | `EpiBranch.removes_onsets(::MyIntervention) = true`, with `EpiBranch.analytic_asymptomatic_share` if its share is exact in closed form | When the closed form of `Isolation` is used |
| An intervention that needs a step of the progression | `EpiBranch.required_transitions(::MyIntervention) = (Testing,)`, say | When a `ModelSpec` is built |
| An intervention that holds a part with hooks of its own | `EpiBranch.trait_components(::MyIntervention)` returning the parts | When a `ModelSpec` is built |
| A condition that starts a schedule | A type `<: AbstractTrigger` with `is_triggered!`; `trigger_can_lapse` and `required_transitions` if the defaults do not fit; `infection_threshold` only if the trigger depends on nothing but the cumulative number of infections | Each time the schedule is checked |
| A capacity limit | `CapacityConstrained(iv; budget_per_period = ...)`, with `capacity_key` and `capacity_time_key` for `iv` (or for its `TraceAction`, for `ContactTracing`) | When actions are admitted, once per case; or, for an effect `iv` writes directly in `resolve_individual!`, right after that hook runs |
| A capacity limit per group of the population, such as a district or centre | Nothing: `CapacityConstrained(iv; budget_per_period = PerGroup(...))` finds each person's group | When actions are admitted, once per case |
| How a `MassVaccination` spreads its doses over a group | A type `<: AbstractDosing` and `EpiBranch.protected_by_doses` | When the campaign's dose budget is given, on a branching process and on the count-level path |
| A campaign that doses the population from a budget, taking its doses from the susceptibles that infection has left | `EpiBranch.population_ledger(iv, population, window, budget)` returning a ledger, and `EpiBranch.protected_share(ledger, state, group, t)` for it, next to `acts_on_population`. A wrapper forwards `population_ledger`; `CapacityConstrained` supplies the budget, and the ledger reads it with `EpiBranch.doses_between(budget, t0, t1; group)` | At run start, once, and each time a contact is thinned against the population on a branching process |
| The effect of an intervention on counts of cases or compartments | `EpiBranch.gives_group_doses(iv)` and the `EpiBranch.dose_*` facts of its dose | When a model of counts or compartments reads the specification |
| An exact effect on the offspring distribution | `analytic_offspring_effect` for an intervention | Closed-form results on a `ModelSpec` |
| A model, attribute or progression transition that leaves the single-type offspring law exactly as drawn | `EpiBranch.offspring_law_unchanged` | The chain-size likelihood's analytical path |
| A progression transition that reports cases with a fixed probability, and the time it reports from | `EpiBranch.reporting_probability`, `EpiBranch.reporting_from` | The chain-size closed forms and `end_of_outbreak_probability`, which thin by it |
| An attribute that sets the onset time, with its incubation period and asymptomatic share | `EpiBranch.onset_law` | The analytic effect of `Isolation` and the closed forms for reporting timed from onset |
| An attribute builder or progression step whose delays are all on whole time steps | `EpiBranch.whole_step_delays`, answering `true`; the default `false` runs the model as individuals | `simulate` choosing the count-level path for a `ModelSpec` |
| The count-level path for a transmission model | `EpiBranch.count_rule(model)` returning a `CountRule`, `OffspringCountRule` or `CountRules` | `simulate` for a run counts can answer |
| A stopping rule | A type `<: AbstractStoppingRule` and `should_stop` | Each step |
| A case definition | A type `<: AbstractCaseDefinition` and `EpiBranch.classify_case`, or a function `history -> label`; `relevant_events` to name the events it reads | After the run, at each time an event was recorded on a case |
| A contact recorder | A type `<: ContactRecorder` and `records_contacts` | Continuous-time models, each blocked proposal |
| A terminal clinical transition | A type `<: AbstractClinicalTransition` with `is_terminal`, `terminal_event`, `terminal_target` | When a case is settled |
| Population characteristics | A function `(rng, ind) -> nothing` | When a person is created |
| Several population characteristics | `[f1, f2, ...]` | When a person is created |
| Offspring as a function | A function `(rng, ind) -> Int` | Offspring draw |
| Multi-type offspring as a function | A function `(rng, ind) -> Vector{Int}` | Offspring draw |
| An offspring specification | A type with `draw_offspring` and `chain_size_distribution` | Offspring draw and closed-form results |
| An offspring specification, generation time or transmission model that reads nothing a case's settlement writes | `EpiBranch.reads_settled_state(::YourType) = false` | Tracing rings of depth 2 or more |
| A transmission model | A type `<: TransmissionModel` with `generate_offspring` (offspring-driven) or `initialise_state` and `contacts_of` (structure-driven), or `EpiBranch.simulate_once` running `EpiBranch.sellke_race!` (its own continuous-time loop); optionally `single_type_offspring` and accessors | Simulation and closed-form results |
| A transmission route | `RouteWindow(name; from, until, kernel, reach)` on a model that reads routes | Continuous-time models, each case |
| A route that finds its own contacts rather than listing them | `EpiBranch.proposes_own_contacts(route) = true` on its `reach`, with `EpiBranch.propose_along` and `EpiBranch.route_pair_kernel`; `EpiBranch.pending_beyond` if it samples only up to the time limit of the run (such a run cannot be continued by `simulate(model, state; max_time)` unless the route is `EpiBranch.MassAction` or wraps it, handing `EpiBranch.resumable_route` and `EpiBranch.resume_route!` to the route it wraps) | Continuous-time models with routes, each case |
| Structured mixing in a closed population | `MixingProcess(; population, mixing_by, mixing)` (or `rate`): the characteristics that define the groups, the group sizes, and how the groups mix, as contacts per person or a rate per pair (or any `rate` between one person in each of two groups) | Simulation |
| A clinical transition | A type `<: AbstractClinicalTransition` with `initialise_individual!` and `resolve_individual!`; `is_terminal`, `terminal_event` and `terminal_target` if terminal; `transition_loglik` to evaluate it | When a case is settled |
| A calendar schedule for a contact interval | A type with `calendar_multiplier`, and `next_calendar_break` or `EpiBranch.calendar_shape(::YourSchedule) = EpiBranch.SmoothCalendar()` | Simulation and likelihood |
| A contact-interval kernel whose no-contact draws stop early | `EpiBranch.remaining_hazard(::YourKernel, t)`, an upper bound on the hazard still to come after `t` (`nothing`, the default, keeps the slow search); `HazardKernel` takes it as `remaining = t -> bound` | Simulation, plain and under a smooth calendar |
| A pairwise likelihood for a contact structure | A type `<: InfectionLayer` with `contact_structure`; `compile_contact_pairs` and `pairwise_surv_loglik` then apply | Likelihood |
| A grouping of pairwise likelihood terms | A type `<: EpiBranch.PairwiseReduction` with `EpiBranch.ngroups` and `EpiBranch.group`, run with `EpiBranch.pairwise_reduce` | Likelihood |
| The likelihood of the natural history | `progression_loglik(spec, individuals)`; built-in transitions work as they are, one of your own needs `transition_loglik` | Likelihood |
| An observation model | A type `<: ObservationModel` with `observe(base, ::YourObs)` (closed form) and/or `apply_observation!(::YourObs, state, rng)` (simulation) | Closed-form results and fitting |
| A signal read off a simulated state | A type `<: Signal` callable as `sig(state, interval)` | `SignalData`'s `loglikelihood` |
| A chain-size distribution to fit chain sizes with | A type `<: ChainSizeLaw` with `logpdf` | Likelihood |
| Per-cluster information | Either computed into existing `ChainSizes` fields, or a new data type with a `loglikelihood` method that passes each group to `loglikelihood(ChainSizes(sizes; seeds), offspring)` | Likelihood |
| A per-person or per-pair draw that should stay aligned under `CommonRandomNumbers` | `EpiBranch.stream(rng, id, purpose)` in place of `rng` | Wherever the draw happens |
