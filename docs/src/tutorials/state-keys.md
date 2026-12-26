# How the reserved keys are used

Details of the vaccination, early-ending, isolation, tracing and state-time keys listed in [Reserved keys](reserved-keys.md).

## Vaccination keys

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

## Infections ended early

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

## Isolation keys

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

## Tracing keys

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

## State times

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
