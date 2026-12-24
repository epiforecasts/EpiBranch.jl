# Ring vaccination

Does vaccinating the traced contacts of cases add anything to isolation and contact tracing? This page compares ring vaccination with those two measures alone, then looks at delays to immunity, counting doses and wider rings.

It uses the outbreak model of [Isolation and contact tracing](interventions.md), with its `scenario` helper and its use of [`containment_probability`](@ref). The page on [vaccine effects](vaccine-effects.md) explains what a dose does.

```@example vaccination
using EpiBranch
using Distributions
using StableRNGs

clinical = clinical_presentation(incubation_period = LogNormal(1.5, 0.5))

scenario(interventions = AbstractIntervention[], attributes = clinical) =
    ModelSpec(BranchingProcess(Poisson(3.0), Exponential(5.0)); interventions, attributes)

iso = Isolation(delay = Exponential(2.0), duration = Inf)
ct = ContactTracing(
    probability = 0.7, delay = Exponential(1.0),
    action = Quarantine(duration = Inf)
)
nothing # hide
```

`iso` isolates symptomatic cases a mean of 2 days after onset, for good. `ct` traces 70% of their contacts a mean of 1 day after the infector's isolation and quarantines them, also for good.

[`RingVaccination`](@ref) vaccinates traced contacts and needs
[`ContactTracing`](@ref) in the same scenario:

```@example vaccination
rv = RingVaccination(leaky_efficacy = 0.8)

rng = StableRNG(42)
results = simulate(scenario([iso, ct]), 200; max_cases = 500, rng = rng)
println("Isolation + tracing: $(round(containment_probability(results).proportion, digits=3))")

rng = StableRNG(42)
results = simulate(scenario([iso, ct, rv]), 200; max_cases = 500, rng = rng)
println("Isolation + tracing + ring vaccination: $(round(containment_probability(results).proportion, digits=3))")
```

!!! warning "Under this tracing, vaccination makes no difference"
    The two numbers are identical, by construction. Tracing starts after the
    infector is isolated, and isolation already stops any further exposure
    of their contacts. A dose that protects against future exposure
    (`leaky_efficacy`) has nothing left to prevent, with or without quarantine.

    `leaky_efficacy` matters only where a contact can still be exposed after being
    traced: under leaky isolation (`post_isolation_transmission > 0`), with a
    finite isolation `duration` that releases the infector while the contact
    is still susceptible, when tracing starts before the infector is isolated
    (for example `eligibility = OnSymptomOnset()`), or in a ring wider than
    direct contacts (`depth > 1`) that passes through people who keep
    transmitting after they are traced. To protect contacts who have already
    been exposed, use `post_exposure_efficacy` or `infectiousness_efficacy` (see
    [Protecting a contact who has already been exposed](@ref)).

Tracing that starts at the infector's symptom onset, before isolation, and
does not quarantine, leaves contacts exposed after the trace, and there the
dose acts. These comparisons need many outbreaks. Calling
[`containment_probability`](@ref) on the model directly keeps one outbreak in
memory at a time, instead of all of them from `simulate`:

```@example vaccination
ct_onset = ContactTracing(probability = 0.7,
    delay = Exponential(1.0),
    eligibility = OnSymptomOnset(), action = FlagOnly())

for (label, interventions) in (
        ("no vaccination", [iso, ct_onset]),
        ("ring vaccination", [iso, ct_onset, rv]))
    p = containment_probability(scenario(interventions), 1000;
        max_cases = 500, rng = StableRNG(42)).proportion
    println(rpad(label, 20), round(p, digits = 3))
end
```

!!! note "Compare many replicates"
    Two scenarios run once each can differ by chance, and adding a dose can even seem to lower containment. Compare scenarios over many simulated outbreaks, and check that a difference is larger than the Monte Carlo error: for a containment probability `p` estimated from `n` outbreaks the standard error is about `sqrt(p * (1 - p) / n)`.

## Delay to immunity

A vaccine that takes time to protect can be too late. Here protection starts 7 days after the dose, and we compare it with no vaccination and with same-day protection over more outbreaks. [`containment_difference`](@ref) with `paired = true` runs each pair of models from the same random numbers and keeps only whether each run was contained. It reports the containment with each model and the difference with its Monte Carlo standard error (MCSE):

```@example vaccination
rv_delayed = RingVaccination(leaky_efficacy = 0.8, delay_to_immunity = 7.0)

n_delay = 4000
base_delay = scenario([iso, ct_onset])
for (label, interventions) in (
        ("same-day protection", [iso, ct_onset, rv]),
        ("7-day delay", [iso, ct_onset, rv_delayed]))
    diff = containment_difference(scenario(interventions), base_delay, n_delay;
        max_cases = 500, paired = true, seed = 42, parallel = true)
    println(rpad(label, 22), "containment ", round(diff.a, digits = 3),
        " against ", round(diff.b, digits = 3), " with no vaccination; difference ",
        round(diff.difference, digits = 3), " (MCSE ", round(diff.mcse, digits = 3), ")")
end
```

Contacts infected after the trace are infected in the days between the trace
and their infector's isolation. Here the trace comes a mean of 1 day after
onset and the isolation a mean of 2 days after it, so that gap is longer than
a week for only about 2% of contacts. A dose that protects 7 days later comes
too late for almost all of them. Runs of 20,000 outbreaks put the 7-day
result level with no vaccination, so any gap between the two above is
simulation error.

## Counting doses

A run stopped at `max_cases` leaves the last cases' contacts undecided and
not yet vaccinated, so the run here is bounded by generations instead:
`max_generations = 5`, with `max_cases = nothing`, draws no contacts for
cases in the fifth generation and leaves every earlier case with all its
contacts decided. `condition = 50:200` keeps simulating until an outbreak
stops with between 50 and 200 cases and returns it.
`count(is_vaccinated, individuals(state))` then counts everyone vaccinated,
like `sum(is_vaccinated(x))` in R:

```@example vaccination
rng = StableRNG(42)
state = simulate(scenario([iso, ct, rv]); condition = 50:200,
    max_cases = nothing, max_generations = 5, rng = rng)
n_vaccinated = count(is_vaccinated, individuals(state))
n_infected = count(is_infected, individuals(state))
# Cases in the fifth generation drew no contacts to vaccinate
n_complete = count(ind -> is_infected(ind) && ind.generation < 5, individuals(state))
println("Vaccinated: $n_vaccinated, Infected: $n_infected")
println("Doses per case: $(round(n_vaccinated / n_complete, digits = 1))")
```

The doses per case divide by the cases before the fifth generation, the ones
whose contacts could be traced and vaccinated.

## Rings beyond direct contacts

By default tracing reaches a case's direct contacts. `depth = 2` also traces
the contacts of those contacts, the second ring that Ebola ring vaccination
protocols vaccinate around a confirmed case. An infected contact who meets the
tracing trigger starts a ring of their own. Contacts who do not start a ring
of their own (those not infected, or infected without meeting the trigger,
such as asymptomatic contacts) are followed one step further so the ring can
extend past them. The same
`RingVaccination` vaccinates everyone in the ring:

```@example vaccination
ct2 = ContactTracing(
    probability = 0.7, delay = Exponential(1.0),
    action = Quarantine(duration = Inf), depth = 2
)

rng = StableRNG(42)
state = simulate(scenario([iso, ct2, rv]); condition = 50:200,
    max_cases = nothing, max_generations = 5, rng = rng)
doses_depth2 = count(is_vaccinated, individuals(state))
n_complete2 = count(ind -> is_infected(ind) && ind.generation < 5, individuals(state))
println("Doses with a second ring: $doses_depth2, ",
    "per case: $(round(doses_depth2 / n_complete2, digits = 1))")
```

The second ring around a case in the fourth generation would reach the
sixth, past the bound, so the doses per case here are an underestimate. A
wider ring reaches more people and uses more doses, but the extra doses
protect only people still exposed after they are traced. Here every infected
ring member with symptoms is isolated and starts a ring of their own. Their
contacts are traced after that isolation, when the doses of the second ring have
nothing left to protect against. The second ring prevents infections when it passes
through people who keep transmitting after they are traced, such as
asymptomatic contacts under tracing without quarantine. Compare dose counts
and containment across depths for your own setting.

