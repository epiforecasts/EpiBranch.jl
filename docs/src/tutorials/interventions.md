# Isolation and contact tracing

How much do isolating cases and tracing their contacts reduce the chance that
an outbreak takes off? This page builds up from no interventions to isolation,
contact tracing and interventions that start part-way through an outbreak, and
compares the probability that each scenario is contained. Vaccination is on
the next page, [Vaccination](vaccination.md).

Each case infects its secondary cases at times drawn from the generation time
distribution, counted from the case's own infection: infectiousness starts at
infection, with no separate latent period. Isolation stops transmission from
the moment a case is isolated. A secondary case is infected only if their
infection would have happened before their infector was isolated: whichever
happens first decides. Isolation follows symptom onset, and how much it
prevents depends on how the incubation period compares with the generation
time. With a plain generation-time distribution, as used on this page, each generation time is drawn independently of the case's incubation period. The share of transmission before onset is then `P(G < incubation)` for independent draws of the two. A short incubation period relative to the generation time leaves most transmission after onset, where isolation can stop it; a long one leaves most of it before onset, when isolation cannot act. To link the timing of transmission to each case's own onset instead, use [`incubation_linked_generation_time`](@ref). More generally, `generation_time` can be any `ind -> Distribution`. Such a function can place a custom infectiousness profile relative to each case's onset, for example `ind -> truncated(incubation_period(ind) + profile, 0, Inf)`. `clinical_presentation` draws an incubation period for asymptomatic cases too, as the time onset would have happened, so `incubation_period(ind)` is defined for them.

All times on this page are in days. Everything here needs only keyword
arguments; if Julia syntax such as `;` in a function call or `x -> ...` is new,
see [Julia for R users](../julia-for-r-users.md).

## Without interventions

The outbreak model throughout has a Poisson offspring distribution with mean
3 (R = 3, well above the threshold of 1, with no superspreading) and an
exponential generation time with mean 5 days. Isolation needs to know when
each case develops symptoms, and that takes an incubation period.
[`clinical_presentation`](@ref) adds one. `LogNormal(1.5, 0.5)` takes the
mean and standard deviation of the log and has a median of about 4.5 days. These values illustrate the method and do not describe a particular
pathogen.

A scenario is the outbreak model plus its interventions. The helper
`scenario` below builds one: `scenario([iso])` is the model with isolation,
and `scenario()` is the model with none. `AbstractIntervention[]` is an empty
list of interventions. Copy the helper as it is.

```@example interventions
using EpiBranch
using Distributions
using StableRNGs

clinical = clinical_presentation(incubation_period = LogNormal(1.5, 0.5))

scenario(interventions = AbstractIntervention[], attributes = clinical) =
    ModelSpec(BranchingProcess(Poisson(3.0), Exponential(5.0)); interventions, attributes)

rng = StableRNG(42)
results_baseline = simulate(scenario(), 200; max_cases = 500, rng = rng)
println("Containment (no interventions): $(round(containment_probability(results_baseline).proportion, digits=3))")
```

This simulates 200 outbreaks, each starting from one index case and stopped
once it reaches `max_cases = 500` cases. `StableRNG(42)` sets the random seed,
and the page gives the same numbers every time it is built.
[`containment_probability`](@ref) is the proportion of simulated outbreaks
that died out before reaching that cap (see the
[glossary](../glossary.md)). With R = 3 most outbreaks are not contained.

## Isolation

[`Isolation`](@ref) isolates symptomatic cases after a delay from symptom
onset. `delay = Exponential(2.0)` is a delay with mean 2
days, and `duration = 7.0` releases each case after 7 days:

```@example interventions
iso = Isolation(delay = Exponential(2.0), duration = 7.0)

rng = StableRNG(42)
results = simulate(scenario([iso]), 200; max_cases = 500, rng = rng)
println("Containment (isolation): $(round(containment_probability(results).proportion, digits=3))")
```

The sooner a case is isolated after symptom onset, the fewer of their
secondary cases are infected. Varying the mean delay:

```@example interventions
for d in [0.5, 2.0, 10.0]
    # `let` keeps the loop's own `iso` and `rng` apart from the ones above.
    let iso = Isolation(delay = Exponential(d), duration = 7.0),
        rng = StableRNG(42)
        results = simulate(scenario([iso]), 200; max_cases = 500, rng = rng)
        println("Mean delay $d days: containment = $(round(containment_probability(results).proportion, digits=3))")
    end
end
```

Containment falls as the delay grows. With a mean delay of 10 days most
cases have done their transmitting before they are isolated.

### Leaky isolation

Isolation is rarely perfect: household members, for example, are still
exposed. `post_isolation_transmission = 0.3` makes an isolated case 30% as
infectious as before. Imperfect isolation like this is called leaky:

```@example interventions
iso_leaky = Isolation(delay = Exponential(2.0), post_isolation_transmission = 0.3, duration = 7.0)

rng = StableRNG(42)
results = simulate(scenario([iso_leaky]), 200; max_cases = 500, rng = rng)
println("Leaky isolation: $(round(containment_probability(results).proportion, digits=3))")
```

That falls between the 0.04 with no isolation and the 0.12 the same isolation
gives when it holds completely. All three numbers are noisy at 200 outbreaks;
runs of 5,000 put leaky isolation at about 60% of the benefit complete
isolation buys. Keeping a third of a case's infectiousness costs a good part
of what isolation achieves without undoing it.

### Isolation duration

`duration` sets how long a case stays isolated. It has no default, because
the length of isolation is a modelling choice. It takes a number of days,
a distribution, or a function of the random number generator and the
individual, `(rng, ind) -> ...`, in the same way as
`delay`. `Inf` keeps a case isolated for good. A finite
value releases them. A released case who is still infectious transmits again:
a secondary case whose infection would fall after the release is not
prevented. A duration of 0 stops no transmission at all.

A finite duration means "isolated for the rest of the infectious period"
only when infectiousness ends before the duration runs out. The
generation time here has no upper limit, so cases released after the 7 days
above can still infect people. Isolation follows onset and always starts after
infection. Removing a contact before they are infected is quarantine, below.

With a finite duration, the line list from [`linelist`](@ref) gains a
`date_isolation_release` column, the date each isolated case was released.

!!! warning "Release ends leaky isolation too"
    A released leaky case goes back to full infectiousness. A finite
    duration can change a leaky model's final outbreak size by an order of
    magnitude.

!!! note "Release on the network, household and homogeneous models"
    The network, household and homogeneous-mixing models (see
    [Networks](networks.md), [Households](households.md) and
    [Homogeneous models](homogeneous.md)) release isolated cases in the same
    way. The same holds for an isolation switched on or off with
    [`Scheduled`](@ref), below, including a complete isolation with
    `duration = Inf`, or a quarantine with no end: the schedule ending
    releases it on those models too.
    A case isolated for a week part-way through a month of infectiousness
    transmits again for the rest of that month.

## Contact tracing

[`ContactTracing`](@ref) finds the contacts of a case. Each contact is found
with `probability` 0.7. The `delay` (mean 1 day) is the
time from the infector's isolation until the contact is traced.

Isolation applies to cases; quarantine applies to traced contacts who are not
yet known to be cases. The `action` keyword, which has no default, says what
happens to a traced contact:

- `action = Quarantine(duration = Inf)` quarantines the contact at the trace.
  They stop transmitting from then on, even before any symptoms.
- `action = FlagOnly()` only flags the contact as traced. They keep
  transmitting. If they develop symptoms, they are isolated at onset or at
  the trace, whichever is later, unless the usual onset-to-isolation delay
  would isolate them sooner. Asymptomatic contacts are never isolated.
  `FlagOnly(follow_up = 21.0)` follows a contact for 21 days after the trace:
  one whose onset comes later is not isolated because of the trace.
- `action = RecordOnly()` only records the trace (`is_traced`, `trace_time`).

Until the section on scheduled interventions, isolation and quarantine last
indefinitely (`duration = Inf`), to keep the comparisons about tracing.

```@example interventions
iso = Isolation(delay = Exponential(2.0), duration = Inf)
ct = ContactTracing(
    probability = 0.7, delay = Exponential(1.0),
    action = Quarantine(duration = Inf)
)

rng = StableRNG(42)
results = simulate(scenario([iso]), 200; max_cases = 500, rng = rng)
println("Isolation alone: $(round(containment_probability(results).proportion, digits=3))")

rng = StableRNG(42)
results = simulate(scenario([iso, ct]), 200; max_cases = 500, rng = rng)
println("Isolation + tracing: $(round(containment_probability(results).proportion, digits=3))")
```

Quarantine stops transmission from secondary cases before they show
symptoms, and containment rises above isolation alone with the same
indefinite isolation.

[`Quarantine`](@ref)'s `duration` takes the same values as isolation's, and
has no default either. With `Inf`, a traced contact who escaped infection by
the traced case but is infected later through another route stays blocked
for good. A finite duration releases the contact. Once released, an infected
contact transmits like anyone else. Here each quarantine lasts on
average 5 days:

```julia
ContactTracing(
    probability = 0.7, delay = Exponential(1.0),
    action = Quarantine(duration = Exponential(5.0))
)
```

### Default tracing trigger

By default, a contact is traced once their infector has developed symptoms
and been isolated, and the delay counts from the isolation. Real
programmes start tracing on different events. The `eligibility` keyword sets
the trigger:

| Trigger | Traces once the infector… | Delay counts from |
|---|---|---|
| [`SymptomaticParent`](@ref) (default) | has developed symptoms and been isolated | isolation |
| [`OnSymptomOnset`](@ref) | develops symptoms | symptom onset |
| [`OnLabConfirmation`](@ref) | has tested positive | isolation |
| [`OnIsolation`](@ref) | has been isolated | isolation |
| [`TraceEveryone`](@ref) / [`TraceNobody`](@ref) | has been isolated / never | isolation |

Every trigger except `OnSymptomOnset` waits for the infector's isolation, so
even under `TraceEveryone` the contacts of an infector who is never isolated
(asymptomatic and never quarantined, or symptomatic but missed by the test
and never traced) are never quarantined or isolated through tracing.
[`is_traced`](@ref) still marks them as traced.

Under `OnSymptomOnset` the delay keeps its keyword name,
`delay`, but counts from onset:

```@example interventions
# Begin tracing as soon as the infector shows symptoms, without waiting
# for a positive test or for isolation.
ct_fast = ContactTracing(probability = 0.7, delay = Exponential(1.0),
    action = Quarantine(duration = Inf), eligibility = OnSymptomOnset())
nothing # hide
```

Triggers combine with and (`&`), or (`|`) and not (`!`):

```@example interventions
# Trace suspected or lab-confirmed cases.
elig = OnSymptomOnset() | OnLabConfirmation()

# Trace symptomatic infectors who are never isolated (for example, those
# who test negative), from their onset.
elig_gap = OnSymptomOnset() & !OnIsolation()

ct_combined = ContactTracing(probability = 0.7, delay = Exponential(1.0),
    action = Quarantine(duration = Inf), eligibility = elig)
nothing # hide
```

To write a trigger of your own, such as one that depends on the infector's
age, see [Eligibility for contact tracing](@ref).

## Asymptomatic cases and test sensitivity

A fraction `prob_asymptomatic` of cases never develop symptoms, and
symptom-driven isolation misses them. Here asymptomatic cases are as
infectious as symptomatic ones, as `clinical_presentation` assumes by default.
The end of this section shows how to lower it.
`test_sensitivity` is the probability that a
symptomatic case tests positive and is isolated; the rest are missed:

```@example interventions
disease_hard = clinical_presentation(
    incubation_period = LogNormal(1.5, 0.5),
    prob_asymptomatic = 0.3,
)
iso_imperfect = Isolation(delay = Exponential(2.0), test_sensitivity = 0.8, duration = Inf)
rng = StableRNG(42)
results = simulate(scenario([iso_imperfect, ct], disease_hard), 200; max_cases = 500, rng = rng)
println("30% asymptomatic, 80% test sensitivity: $(round(containment_probability(results).proportion, digits=3))")
```

Containment is lower than with isolation and tracing when every case is
symptomatic and detected, above. A missed case keeps transmitting until
something else reaches it, and tracing reaches some of them: a symptomatic
case quarantined as someone else's contact counts as isolated, which together
with its symptoms satisfies the default trigger, so its own contacts are
traced after all. Here that happens to 42% of the symptomatic cases the test
misses. Asymptomatic cases are quarantined at the same rate, which stops them
transmitting but never starts tracing from them, since the default trigger
asks for symptoms as well as isolation. Not one contact of an asymptomatic
case is traced in these runs, quarantined or not. Leaving out the contacts
still undecided when a run reached the cap, the contacts of asymptomatic
cases are the largest block of untraced contacts: 27,830 of 52,373.

To make asymptomatic cases less infectious, list `transmission_traits` after `clinical_presentation`, with an infectiousness that depends on whether the case is asymptomatic:

```julia
disease_less_infectious = [
    clinical_presentation(
        incubation_period = LogNormal(1.5, 0.5),
        prob_asymptomatic = 0.3,
    ),
    transmission_traits(infectiousness = (rng, ind) -> ind.state[:asymptomatic] ? 0.5 : 1.0),
]
```

Use `transmission_traits` for traits known when the case is created (age, sex, whether the case is asymptomatic), because it draws its factor then. A change during the infection, such as tracing or quarantine, needs an intervention. Combining the two is tracked in #972. Other links between symptoms and infectiousness, such as more contacts, a shorter infectious period or a within-host trajectory, are stated in [Asymptomatic cases and how symptoms link to infectiousness](asymptomatic.md).

Asymptomatic cases can also have their own incubation period. Every case draws one, an asymptomatic case's included, and it sets the timing that [`incubation_linked_generation_time`](@ref) reads where there is no onset. Give `incubation_period` a function of the random number generator and the individual instead of a distribution. `:asymptomatic` is set before the draw, so the function can use it, or any trait set by an earlier attribute such as age:

```julia
disease_own_timing = clinical_presentation(
    incubation_period = (rng, ind) -> rand(
        rng, ind.state[:asymptomatic] ? LogNormal(1.2, 0.5) : LogNormal(1.5, 0.5)
    ),
    prob_asymptomatic = 0.3,
)
```

The closed forms that read the incubation period directly, such as the analytic effect of `Isolation`, need a distribution and refuse a function with an error; simulate instead.

## Contact tracing workload

The simulation keeps everyone each case could have infected, including those
who were not infected. It can therefore count how many contacts tracing reached as a
measure of workload. A run stopped at `max_cases` leaves the last cases'
contacts undecided, so this one is bounded by generations instead:
`max_generations = 5`, with `max_cases = nothing`, draws no contacts for
cases in the fifth generation and leaves every earlier case with all its
contacts decided. `condition = 50:200` keeps simulating until an outbreak
stops with between 50 and 200 cases, and returns that one outbreak. The one
here had not died out when it reached the bound:

```@example interventions
rng = StableRNG(42)
state = simulate(scenario([iso, ct]); condition = 50:200,
    max_cases = nothing, max_generations = 5, rng = rng)

contacts = length(individuals(state))
infected = count(is_infected, individuals(state))
traced = count(is_traced, individuals(state))
# Cases in the fifth generation drew no contacts to trace
complete = count(ind -> is_infected(ind) && ind.generation < 5, individuals(state))
println("Contacts: $contacts, Infections: $infected, Traced: $traced")
println("Traced contacts per case: $(round(traced / complete, digits=1))")
```

`count(is_traced, individuals(state))` counts the people for whom `is_traced`
is true, like `sum(is_traced(x))` in R. Every contact generated is
infected unless an intervention prevents it. The gap between contacts and
infections is the number of infections isolation and quarantine prevented.
The traced contacts per case divide by the 69 cases before the fifth
generation, the ones whose contacts could be traced.

## Interventions that start or stop during the outbreak

In real outbreaks interventions are rarely in place from the start. Testing
may begin on day 14, or contact tracing once cases pass a threshold.
[`Scheduled`](@ref) sets when an intervention begins or ends. The examples
in this section go back to the 7-day isolation from the start of the page,
and compare with its result.

Whether a scheduled isolation or contact tracing reaches a case is checked
against the action's own day, not the case's infection time, exactly as a
scheduled [vaccination](vaccination.md)'s dose is. With testing from day 10,
someone whose isolation would fall on day 9 is never isolated, but someone
infected on day 8, with symptom onset on day 9 and a 2-day delay putting
their isolation on day 11, is isolated after all: the policy reaches them
once their own isolation falls inside its window, whatever day they were
infected on.

```@example interventions
# Testing starts on day 10
iso_delayed = Scheduled(Isolation(delay = Exponential(2.0), duration = 7.0); start_time = 10.0)

rng = StableRNG(42)
results = simulate(scenario([iso_delayed]), 200; max_cases = 500, rng = rng)
println("Isolation from day 10: $(round(containment_probability(results).proportion, digits=3))")
```

Containment is lower than with isolation from the start, because the first
cases, when the outbreak is smallest and easiest to stop, are not isolated.

A start can also follow the case count:

```@example interventions
# Start contact tracing after 20 cumulative cases
iso = Isolation(delay = Exponential(2.0), duration = 7.0)
ct_triggered = Scheduled(
    ContactTracing(probability = 0.7, delay = Exponential(1.0),
        action = Quarantine(duration = Inf));
    start_after_cases = 20,
)

rng = StableRNG(42)
results = simulate(scenario([iso, ct_triggered]), 200; max_cases = 500, rng = rng)
println("Tracing after 20 cases: $(round(containment_probability(results).proportion, digits=3))")
```

Tracing that waits for 20 cases misses the contacts of the first cases, and
it changes nothing in outbreaks that die out before reaching 20. The result
is therefore close to 7-day isolation alone; with 200 simulations, a difference of
a few percentage points either way is within simulation noise.

`start_after_cases` counts every infection as it happens, including
asymptomatic and missed cases that a surveillance system would not see. A
programme that starts once the health system has confirmed 20 cases uses
[`ReportedCases`](@ref) instead, passed as `start_after`. It counts only cases
with a [`Reporting`](@ref) event dated on or before the current simulation
day, so the model needs `Reporting` in its `progression`. Here a fifth of cases
are reported, about 2.8 days after onset:

```@example interventions
progression = [
    Reporting(delay = LogNormal(1.0, 0.3), probability = 0.2),
    Recovery(delay = LogNormal(2.0, 0.4)),
]
ct_on_reports = Scheduled(
    ContactTracing(probability = 0.7, delay = Exponential(1.0),
        action = Quarantine(duration = Inf));
    start_after = ReportedCases(20),
)
model = ModelSpec(BranchingProcess(Poisson(3.0), Exponential(5.0));
    progression, interventions = [iso, ct_on_reports], attributes = clinical)

state = simulate(model; max_cases = 500, rng = StableRNG(42))
reported = count(
    ind -> get(ind.state, :reporting_time, Inf) <= state.max_infection_time,
    individuals(state))
println("Cases: $(state.cumulative_cases), reported by the end: $(reported)")
```

Far fewer cases are reported than infected, so 20 reports take much longer to
accumulate than 20 infections. [`Infections`](@ref) is the trigger
`start_after_cases` builds, and a trigger of your own works the same way (see
[A trigger of your own](@ref)).

Start and end times can be combined:

```@example interventions
# Isolation only for cases whose own isolation falls between day 5 and day 30
iso_window = Scheduled(Isolation(delay = Exponential(1.0), duration = 7.0);
    start_time = 5.0, end_time = 30.0)
nothing # hide
```

The end is checked the same way: a case whose own isolation would fall after
day 30 is not isolated. The end also stops isolations already under way, by a
different route. Once the simulation's clock, the latest infection so far,
passes day 30, isolation no longer blocks any transmission, including from a
case isolated on day 28. A scheduled vaccination keeps protecting after the
schedule ends, since a dose given stands on its own rather than on the
schedule's clock.

For any other trigger, pass a function of the [`SimulationState`](@ref) that
returns `true` while the intervention should be on. This one switches
isolation on from the third generation of transmission, a quantity no real
programme observes but which is useful for exploring the model:

```@example interventions
iso_gen3 = Scheduled(
    Isolation(delay = Exponential(2.0), duration = 7.0),
    state -> state.current_generation >= 3,
)
nothing # hide
```

## Comparing many scenarios

The loops above change one setting at a time. [`scenario_sweep`](@ref) runs every combination of the settings you list and returns a table with one row per combination and its containment probability. Each setting is a vector of the values to try, and `:offspring` is required. Each value of `:interventions` is a whole stack of interventions, given as one vector per scenario. Settings that apply to every run, such as `max_cases` and `rng`, are passed once:

```@example interventions
sweep = scenario_sweep(
    Dict(
        :offspring => [Poisson(1.5), Poisson(3.0)],
        :interventions => [
            [Isolation(delay = Exponential(d), duration = 7.0)]
                for d in [0.5, 2.0, 5.0]
        ],
        :attributes => [clinical],
        :generation_time => [Exponential(5.0)],
    );
    n_sim = 200, max_cases = 500, rng = StableRNG(42),
)
sweep.R = mean.(sweep.offspring)
sweep.mean_delay = [only(i).delay.θ for i in sweep.interventions]
sort(sweep[:, [:R, :mean_delay, :containment_probability]], [:R, :mean_delay])
```

The six rows are the two offspring distributions crossed with the three delays. The `R` and `mean_delay` columns are read back from the offspring distribution and isolation of each scenario. The table is sorted by R and then by delay. Containment is higher with R = 1.5 than with R = 3, and falls in both cases as isolation is delayed.

With a Makie backend loaded, [`containment_plot`](@ref) draws the containment probability against one column, with a line for each value of another.

```@example interventions
using CairoMakie

containment_plot(sweep, :mean_delay; group = :R)
```

### Containment by a chosen week

A simulation that stops at `max_cases` is not extinct, but an outbreak can also be small or slow at a given time. Reports of ringbp results usually count an outbreak as contained when no case has symptom onset in a window of weeks. `is_extinct(state; by_week = ...)` does that: `by_week = 12:20` is `true` when no case has onset in weeks 12 to 20, counted in 7-day blocks from day 0, and a single week takes an integer. The simulation has to run to the end of the window, here day 140, so `max_time = 140.0`:

```@example interventions
model_r15 = ModelSpec(BranchingProcess(Poisson(1.5), Exponential(5.0));
    interventions = [iso], attributes = clinical)
states = simulate(model_r15, 200; max_cases = 500, max_time = 140.0, rng = StableRNG(42))

extinct = mean(is_extinct.(states))
quiet = mean(is_extinct.(states; by_week = 12:20, max_cases = 500))
println("Extinct: $(round(extinct, digits=3)); no onsets in weeks 12-20: $(round(quiet, digits=3))")
```

The two shares differ because they define containment differently: an outbreak that has died out can still have a case with onset inside it, and one that is alive can have none. Pass the same `max_cases` to `is_extinct`: a run stopped at the cap before week 12 has no onsets in the window, and without `max_cases` it would be counted as contained.

## Comparing two responses on shared random numbers

With a plain generator such as `StableRNG`, adding an intervention to a model shifts every later random draw, so two runs with the same seed describe two different outbreaks. Pass [`CommonRandomNumbers`](@ref) as `rng` instead and each chance event, such as a contact time for a pair of people or a draw of an intervention, comes from its own stream keyed by person, pair and purpose. The runs then agree until the added intervention changes something.

The example adds a ring vaccination campaign from day 40 to a network model with contact tracing, and counts who is infected by day 40 in both runs:

```@example interventions
function random_network(rng, n, k)
    adjacency = [Int[] for _ in 1:n]
    for i in 1:n, _ in 1:k
        j = rand(rng, 1:n)
        j == i && continue
        push!(adjacency[i], j); push!(adjacency[j], i)
    end
    return unique!.(adjacency)
end
adjacency = random_network(StableRNG(1), 5_000, 4)
tracing = ContactTracing(OnSymptomOnset(), 0.5, Dirac(3.0), FlagOnly(follow_up = 21.0))
ring = RingVaccination(leaky_efficacy = 0.0, all_or_nothing_efficacy = 1.0,
    coverage = 0.8, delay_to_immunity = 10.0)
network_model(interventions) = ModelSpec(
    NetworkProcess(adjacency, Exponential(30.0); from = :onset, until = (:recovered,));
    progression = [Transition(:onset; from = :infection, delay = Gamma(2, 3)),
        Transition(:recovered; from = :onset, delay = Gamma(2, 4), terminal = true)],
    interventions)
infected_by(state, t) = Set(i for (i, ind) in enumerate(state.individuals)
    if is_infected(ind) && ind.infection_time <= t)

for (name, make_rng) in [("StableRNG", StableRNG), ("CommonRandomNumbers", CommonRandomNumbers)]
    for seed in 1:3
        without = simulate(network_model([tracing]); n_initial = 10, max_time = 60.0, rng = make_rng(seed))
        with = simulate(network_model([tracing, Scheduled(ring; start_time = 40.0)]);
            n_initial = 10, max_time = 60.0, rng = make_rng(seed))
        a, b = infected_by(without, 40.0), infected_by(with, 40.0)
        println(name, " seed ", seed, ": without the campaign ", length(a),
            ", with it ", length(b), ", in both ", length(intersect(a, b)))
    end
end
```

With `StableRNG` the two runs share only the people infected at the start. With `CommonRandomNumbers` the infected sets are identical, so any difference between the runs later on comes from the campaign. Runs on `CommonRandomNumbers` are not run on counts, see [Count simulation](count-simulation.md).

## Writing your own intervention

To write an intervention that is not built in, or to see how the built-in
ones work, see [Writing an intervention](writing-interventions.md).
