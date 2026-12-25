# Custom clinical transitions

A case's own progression (testing, reporting, admission, treatment, recovery or
death) is described by clinical transitions, given as the `progression` of a
`ModelSpec`; the [Clinical transitions](transitions.md) tutorial covers the
built-in ones. A transition of your own subtypes
[`AbstractClinicalTransition`](@ref) and uses the same hooks as an
intervention, called once per case as it is settled: `initialise_individual!`
to set defaults, then `resolve_individual!` to work out what happens to the
case and when. A person who is never infected never has the transition's
values set, so code reading them uses `get` with a default.

## A milestone other transitions can use

Suppose a case is reported only after a positive test, and the reporting delay
counts from the test, not from onset. A `Testing` transition records
`:test_time`, and the built-in `Reporting` then starts from it with
`from = :test_time`. The incubation period is `LogNormal(1.5, 0.5)` and the
test follows onset after `LogNormal(0.5, 0.3)` days (mean and standard
deviation of the log):

```@example transitions_dev
using EpiBranch
using Distributions
using StableRNGs

clinical = clinical_presentation(incubation_period = LogNormal(1.5, 0.5))

struct Testing <: AbstractClinicalTransition
    delay::Distribution
    sensitivity::Float64
end

EpiBranch.required_fields(::Testing) = [:onset_time]

function EpiBranch.initialise_individual!(::Testing, ind, state)
    ind.state[:tested] = false
    ind.state[:test_time] = Inf
    return nothing
end

function EpiBranch.resolve_individual!(t::Testing, ind, state)
    ot = onset_time(ind)
    isnan(ot) && return nothing                        # no symptoms, no test
    rand(state.rng) < t.sensitivity || return nothing  # test misses the case
    ind.state[:tested] = true
    ind.state[:test_time] = ot + rand(state.rng, t.delay)
    return nothing
end

testing = Testing(LogNormal(0.5, 0.3), 0.9)
reporting_after_test = Reporting(delay = LogNormal(0.0, 0.2), from = :test_time)

model = ModelSpec(BranchingProcess(Poisson(2.0), Exponential(5.0));
    progression = [testing, reporting_after_test], attributes = clinical)
state = simulate(model; max_cases = 100, rng = StableRNG(42))

ind = individuals(state)[end]
(onset = onset_time(ind), tested = ind.state[:test_time],
 reported = ind.state[:reporting_time])
```

For a tested case the report follows the test, which follows onset. `Reporting`
skips a case whose `:test_time` is still `Inf` because it was never tested, in
the same way as it skips an asymptomatic case when timed from onset.
Transitions are worked out in the order of the `progression` list, so a
transition that reads another's values must come after it.

## Competing clinical outcomes

[`Death`](@ref) and [`Recovery`](@ref) end the case: they are terminal. Any
transition for which `is_terminal` returns `true`, and which has a
`terminal_event(t, ind)` method returning `(time, label)`, takes part. After
every transition is worked out, the earliest terminal event across the list
becomes the case's outcome, recorded as `:outcome` (the label) and
`:outcome_time`.

A third outcome, loss to follow-up, is another type with these methods.
`terminal_target` names the state it ends in, so EpiBranch can check that an
infectious period ends there (see [Terminal transitions and the end of
transmission](@ref)):

```@example transitions_dev
struct LostToFollowUp <: AbstractClinicalTransition
    delay::Distribution
    probability::Float64
end

EpiBranch.required_fields(::LostToFollowUp) = [:onset_time]
EpiBranch.is_terminal(::LostToFollowUp) = true
EpiBranch.terminal_target(::LostToFollowUp) = :lost

function EpiBranch.initialise_individual!(::LostToFollowUp, ind, state)
    ind.state[:lost_candidate_time] = Inf
    return nothing
end

function EpiBranch.resolve_individual!(t::LostToFollowUp, ind, state)
    ot = onset_time(ind)
    isnan(ot) && return nothing
    rand(state.rng) < t.probability || return nothing
    ind.state[:lost_candidate_time] = ot + rand(state.rng, t.delay)
    return nothing
end

function EpiBranch.terminal_event(::LostToFollowUp, ind)
    t = get(ind.state, :lost_candidate_time, Inf)
    return isfinite(t) ? (t, :lost) : nothing
end

progression = [
    Death(delay = LogNormal(2.5, 0.4), probability = 0.05),
    Recovery(delay = LogNormal(2.0, 0.4)),
    LostToFollowUp(LogNormal(1.5, 0.5), 0.1),
]
model = ModelSpec(BranchingProcess(Poisson(2.0), Exponential(5.0));
    progression = progression, attributes = clinical)
state = simulate(model; max_cases = 200, rng = StableRNG(42))

outcomes = [ind.state[:outcome] for ind in individuals(state) if haskey(ind.state, :outcome)]
(died = count(==(:died), outcomes), recovered = count(==(:recovered), outcomes),
 lost = count(==(:lost), outcomes))
```

Recovery has no probability, and most symptomatic cases recover. Loss
to follow-up, after about 4.5 days from onset (the median of
`LogNormal(1.5, 0.5)`), tends to come before recovery, about 7.4 days, and
death, about 12 days. The cases lost are mostly ones who would otherwise
have recovered. The same pattern works for admission to intensive care, or
outcomes that depend on treatment.

## A transition that does not end the case

A transition that is not terminal leaves out `is_terminal` and
`terminal_event`. It marks a point on the timeline that other transitions or
observation can read. Here reported cases are treated with an antiviral with
some probability:

```@example transitions_dev
struct AntiviralTreatment <: AbstractClinicalTransition
    delay::Distribution
    probability::Float64
end

EpiBranch.required_fields(::AntiviralTreatment) = [:onset_time]

function EpiBranch.initialise_individual!(::AntiviralTreatment, ind, state)
    ind.state[:treated] = false
    ind.state[:treatment_time] = Inf
    return nothing
end

function EpiBranch.resolve_individual!(t::AntiviralTreatment, ind, state)
    ot = onset_time(ind)
    isnan(ot) && return nothing
    get(ind.state, :reported, false) || return nothing   # only reported cases
    rand(state.rng) < t.probability || return nothing
    ind.state[:treated] = true
    ind.state[:treatment_time] = ot + rand(state.rng, t.delay)
    return nothing
end
```

A later `Death` transition can read `:treated` in its probability, so that
treated cases die less often:

```julia
Death(
    delay = LogNormal(2.5, 0.4),
    probability = (rng, ind) -> ind.state[:treated] ? 0.02 : 0.08,
)
```

To let [`progression_loglik`](@ref) evaluate the clinical timeline, the
transition needs a [`EpiBranch.transition_loglik`](@ref) method; without one,
`progression_loglik` stops with an error. It reads back the values
`resolve_individual!` wrote and returns `0.0` when the transition could not
have happened:

```@example transitions_dev
function EpiBranch.transition_loglik(t::AntiviralTreatment, ind)
    ot = onset_time(ind)
    isnan(ot) && return 0.0
    get(ind.state, :reported, false) || return 0.0
    treated = ind.state[:treated]
    time = treated ? ind.state[:treatment_time] : Inf
    occurred = treated && time <= outcome_time(ind)
    ll = EpiBranch.transition_term(
        t.probability, t.delay, ind, ot, occurred;
        censor = min(EpiBranch.infection_aborted_time(ind), outcome_time(ind))
    )
    occurred || return ll
    return ll + logpdf(t.delay, time - ot)
end

treated = ModelSpec(BranchingProcess(Poisson(2.0), Exponential(5.0));
    progression = [Reporting(delay = LogNormal(1.0, 0.3), probability = 0.7),
        AntiviralTreatment(LogNormal(0.5, 0.3), 0.6)],
    attributes = clinical)
treated_state = simulate(treated; max_cases = 200, rng = StableRNG(42))
progression_loglik(treated, treated_state)
```

[`EpiBranch.transition_term`](@ref) gives the term for whether the transition
happened. Reading `t.probability` directly would be wrong in two cases: a
probability built by [`exclusive_probabilities`](@ref), whose alternatives
share one random draw, and a case whose infection ended early, before the
transition could take effect. [The likelihood of a custom transition](@ref)
explains both.

A treatment drawn after the case has died did not happen. The
`censor` passed to `transition_term` above reads it that way, and the
transition says so on the case too with a
[`EpiBranch.censor_after_outcome!`](@ref) method, as the built-in
`Hospitalisation` does. The package calls it once the case's outcome is
known, but only when that outcome ends the clinical course
([`EpiBranch.ends_clinical_course`](@ref), `Death` by default):

```@example transitions_dev
function EpiBranch.censor_after_outcome!(::AntiviralTreatment, ind)
    if ind.state[:treatment_time] > outcome_time(ind)
        ind.state[:treated] = false
        ind.state[:treatment_time] = Inf
    end
    return nothing
end
```
