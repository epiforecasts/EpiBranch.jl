# Custom transitions and other extension points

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
