# Vaccine effects

What does a dose do to a person, and how does each effect change an outbreak? This page covers the five effects of a dose, how protection wanes, the difference between a leaky and an all-or-nothing vaccine, and protecting a contact who is already exposed.

A dose protects from `delay_to_immunity` days after it is given (0 by default). It has up to five effects. The first four are on every vaccination, and `post_exposure_efficacy` is only on [`RingVaccination`](@ref). Three of them act on different things: the vaccinated person's own infection (`leaky_efficacy`), the infections they go on to cause (`infectiousness_efficacy`) and the course of their disease (`disease_efficacy`).

| Parameter | What it does | Acts if protection starts |
|---|---|---|
| `leaky_efficacy` | reduces the probability that an exposure infects a person the vaccine protects | before the exposure |
| `all_or_nothing_efficacy` | the share of vaccinated people the vaccine protects at all (default 1) | when the dose is given |
| `disease_efficacy` | reduces, given infection, the probability of reaching a state of the progression, such as `symptomatic`, `admitted` or `died` | before the transition into that state starts |
| `infectiousness_efficacy` | blocks each onward transmission of any vaccinated case, with this probability (default 0) | before each of their transmissions |
| `post_exposure_efficacy` | an infection the person already has | before symptom onset (if before the exposure, it blocks the infection itself) |

The examples use the outbreak model of [Isolation and contact tracing](interventions.md): a Poisson offspring distribution with mean 3, an exponential generation time with mean 5 days and an incubation period of `LogNormal(1.5, 0.5)`. Infectiousness starts at infection, and all times are in days.

```@example vaccination
using EpiBranch
using Distributions
using StableRNGs

clinical = clinical_presentation(incubation_period = LogNormal(1.5, 0.5))

scenario(interventions = AbstractIntervention[], attributes = clinical) =
    ModelSpec(BranchingProcess(Poisson(3.0), Exponential(5.0)); interventions, attributes)

iso = Isolation(delay = Exponential(2.0), duration = Inf)
nothing # hide
```

## Leaky and all-or-nothing protection

A leaky vaccine has `all_or_nothing_efficacy = 1` and `leaky_efficacy < 1`: everyone vaccinated is partly protected. An all-or-nothing vaccine has `leaky_efficacy = 1` and `all_or_nothing_efficacy < 1`: some are fully protected and the rest not at all. With both below 1 the vaccine lies between the two.

In a branching process every exposure is a different person, so the two give the same results on average for the same measured effect. They differ in models where a person can be exposed more than once, such as households and networks, so compare both where the choice matters.

Whether the vaccine protects a person is drawn first, once per dose. A person it does not protect gets none of the dose's effects, so `disease_efficacy` and `post_exposure_efficacy` are each the protection among people it protects. `infectiousness_efficacy` is not: it applies to every vaccinated case once immune (Shim and Galvani, 2012). Protection that depends on the strength of a person's response needs an effect of your own (see [A custom vaccine effect](@ref)).

At the start of follow-up, the hazard of infection among the vaccinated is `1 - all_or_nothing_efficacy * leaky_efficacy` times that among the unvaccinated. For an all-or-nothing vaccine the reduction in the attack rate equals `all_or_nothing_efficacy`. With `leaky_efficacy < 1` it is smaller for people exposed more often.

!!! note "A fitted `leaky_efficacy` is a hazard ratio"
    In households, on networks and in the other continuous-time models, a `leaky_efficacy` `e` multiplies the hazard of infection by `1 - e`. A person whose risk of infection would be `1 - S` then has risk `1 - S^(1 - e)`, or `1 - r S^(1 - e) - (1 - r) S` when `all_or_nothing_efficacy = r`. Fitting `leaky_efficacy` with `loglikelihood(data, model)` therefore estimates a hazard ratio of `1 - e`, and the reduction in risk, such as the household secondary attack rate, is smaller. To use a published efficacy `VE` against the attack rate as `leaky_efficacy` with `r = 1`, solve `e = 1 - log(1 - (1 - VE)(1 - S)) / log(S)`. For `r < 1` there is no closed form, so compare the two on the risk scale.


## Protection against disease

`disease_efficacy` is a `NamedTuple` keyed by the states of the progression, such as `(symptomatic = 0.5, admitted = 0.8, died = 0.9)`. Each entry is the reduction, given infection, in the probability of reaching that state. It applies to whichever transition leads into the state: [`Hospitalisation`](@ref) (`:admitted`), [`Death`](@ref) (`:died`), [`Reporting`](@ref) (`:reported`) or a [`Transition`](@ref) to a state of your own. A step's `probability` is multiplied by `1 - efficacy` when the person is immune by the time it starts. `symptomatic` is the exception that names no transition: it keeps an infected person who would have had symptoms asymptomatic, so onset-triggered isolation and tracing see fewer cases.

The protection is the reduction among people who are infected anyway, and acts on top of the protection against infection. A reported efficacy `E` against a state usually includes both, so with `E_inf` against infection the entry to give is `1 - (1 - E) / (1 - E_inf)`: `0.75` for `E = 0.9` and `E_inf = 0.6`.

```@example vaccination
progression = [
    Hospitalisation(delay = LogNormal(1.5, 0.4), probability = 0.2),
    Reporting(delay = LogNormal(1.0, 0.4), probability = 0.6),
]

function share_of_cases(vaccine, flag; n = 100)
    model = ModelSpec(
        BranchingProcess(Poisson(3.0), Exponential(5.0));
        interventions = [vaccine], attributes = clinical, progression
    )
    cases = [
        ind for s in simulate(model, n; max_cases = 60, rng = StableRNG(1))
            for ind in individuals(s) if is_infected(ind)
    ]
    return round(count(ind -> get(ind.state, flag, false), cases) / length(cases), digits = 3)
end

# No leaky protection, so the same people are infected in every run.
none = MassVaccination(leaky_efficacy = 0.0, eligibility_time = 0.0)
laddered = MassVaccination(
    leaky_efficacy = 0.0, eligibility_time = 0.0,
    disease_efficacy = (admitted = 0.75, reported = 0.5)
)
println("admitted: ", share_of_cases(none, :admitted), " -> ", share_of_cases(laddered, :admitted))
println("reported: ", share_of_cases(none, :reported), " -> ", share_of_cases(laddered, :reported))
```

## Waning and the end of protection

`leaky_waning` is a function of the days `dt` since the person became immune, giving the fraction of `leaky_efficacy` left, so the protection at time `dt` is `leaky_efficacy * leaky_waning(dt)`. `all_or_nothing_duration` is a distribution (default `Inf`, protection does not end): each person the vaccine protects draws from it once and has no protection against infection after that many days. `leaky_waning` also scales `infectiousness_efficacy`, and neither applies to `disease_efficacy`.

## Which kind of vaccine

The next example prints the share of first-generation contacts that each vaccine blocks, for a vaccine given to everyone on day 0. Contacts are exposed once, at an exponential time with mean 5 days, so each share has a closed form, given in the last column.

```@example vaccination
function blocked_share(vaccination; n = 5000)
    model = ModelSpec(
        BranchingProcess(Poisson(2.0), Exponential(5.0)); interventions = [vaccination]
    )
    state = simulate(
        model; n_initial = n, rng = StableRNG(7), stopping_rules = [MaxGenerations(1)]
    )
    contacts = count(ind -> ind.parent_id != 0, individuals(state))
    return round(1 - (state.cumulative_cases - n) / contacts, digits = 3)
end
mass(; kw...) = MassVaccination(; eligibility_time = 0.0, kw...)

decay = dt -> exp(-dt / 10)
cases = [
    ("leaky, 0.6", mass(leaky_efficacy = 0.6), 0.6),
    ("all-or-nothing, 0.6", mass(leaky_efficacy = 1.0, all_or_nothing_efficacy = 0.6), 0.6),
    ("both, 0.8 and 0.75", mass(leaky_efficacy = 0.8, all_or_nothing_efficacy = 0.75), 0.6),
    ("leaky waning, e^(-dt/10)", mass(leaky_efficacy = 0.9, leaky_waning = decay), 0.9 / 1.5),
    (
        "protection ends, mean 8 days",
        mass(leaky_efficacy = 1.0, all_or_nothing_duration = Exponential(8.0)), 1 / (1 + 5 / 8),
    ),
    (
        "both kinds of waning",
        mass(leaky_efficacy = 0.9, leaky_waning = decay, all_or_nothing_duration = Exponential(8.0)),
        0.9 / (1 + 5 / 10 + 5 / 8),
    ),
]
for (label, vaccine, expected) in cases
    println(rpad(label, 30), blocked_share(vaccine), "  ", round(expected, digits = 3))
end
```

## Variation between people

`leaky_efficacy` takes a number, a `Distribution` or a function `(rng, ind) -> ...`, drawn once per person. A vaccine whose per-exposure protection is `1 - x` with `x ~ Beta(0.27, 0.49)` takes the law of `1 - x`, which is `Beta(0.49, 0.27)`:

```@example vaccination
law = Beta(0.49, 0.27)
println("share blocked: ", blocked_share(mass(leaky_efficacy = law)), ", mean of the law: ", round(mean(law), digits = 3))
```

With a `Distribution`, the parameters can be fitted: the likelihood integrates over the law and is differentiable, and the same holds for `all_or_nothing_duration`. A function has no law to integrate, so the likelihood refuses it.

## Protecting a contact who has already been exposed

Under the default tracing, a contact's infector is already isolated when the contact is traced, so `leaky_efficacy` has nothing to block. The dose can still act on an infection the contact already has:

- **`post_exposure_efficacy`** stops the infection, with that probability, if protection starts before the contact's symptom onset. The contact transmits as usual until then and not at all afterwards. They never develop symptoms and still count as a case, with a `date_infection_aborted` and no onset date in the line list.
- **`infectiousness_efficacy`** leaves the infection and its disease alone, and blocks each of the contact's transmissions after protection starts with that probability.

A dose can set both. Quarantine from the trace already stops later transmission, so the examples here trace without quarantine. The measure is the mean number of secondary cases per traced case. Runs stopped at `max_cases` leave the last cases' contacts undecided, so the function below counts cases from runs bounded at five generations:

```@example vaccination
ct_noquarantine = ContactTracing(probability = 0.7,
    delay = Exponential(1.0), action = FlagOnly())

function secondary_per_traced(runs)
    mean(count(id -> is_infected(individuals(s)[id]), ind.secondary_case_ids)
    for s in runs for ind in individuals(s)
    if is_infected(ind) && is_traced(ind) && ind.generation < 5)
end
traced_runs(interventions) = simulate(scenario(interventions), 400;
    max_cases = nothing, max_generations = 5, rng = StableRNG(42))

for (label, vaccination) in [
    ("no vaccine", nothing),
    ("leaky_efficacy = 0.9", RingVaccination(leaky_efficacy = 0.9)),
    ("infectiousness_efficacy = 0.9",
        RingVaccination(leaky_efficacy = 0.0, infectiousness_efficacy = 0.9)),
    ("post_exposure_efficacy = 0.9",
        RingVaccination(leaky_efficacy = 0.0, post_exposure_efficacy = 0.9)),
]
    interventions = vaccination === nothing ? [iso, ct_noquarantine] :
        [iso, ct_noquarantine, vaccination]
    runs = simulate(scenario(interventions), 400; max_cases = 500, rng = StableRNG(42))
    println(rpad(label, 30), "secondary cases per traced case ",
        round(secondary_per_traced(traced_runs(interventions)), digits = 2),
        ", containment ", round(containment_probability(runs).proportion, digits = 3))
end
```

`infectiousness_efficacy` and `post_exposure_efficacy` reduce the secondary cases per traced case from 1.94 to 1.66 and 1.64, while `leaky_efficacy` changes nothing. Containment rises from 0.15 to 0.232 and 0.218, with a standard error of about 0.02 at 400 outbreaks, so the gap between the two efficacies is within the Monte Carlo error.

### Post-exposure prophylaxis

There is no separate post-exposure prophylaxis (PEP) intervention: antivirals or antibiotics given to traced contacts are a `RingVaccination` dose with `delay_to_immunity = 0` (the default) and a `post_exposure_efficacy`. How much it achieves depends on speed, because protection has to start before symptom onset, and the incubation period here averages about five days:

```@example vaccination
for days in [0.0, 2.0, 5.0, 21.0]
    let pep = RingVaccination(leaky_efficacy = 0.0, post_exposure_efficacy = 0.9,
            delay_to_immunity = days)
        results = traced_runs([iso, ct_noquarantine, pep])
        cases = [ind for s in results for ind in individuals(s)
                 if is_infected(ind) && is_traced(ind)]
        stopped = count(ind -> isfinite(EpiBranch.infection_aborted_time(ind)), cases)
        println("Protection after $(lpad(Int(days), 2)) days: ",
            round(Int, 100 * stopped / length(cases)), "% of traced cases stopped, ",
            "secondary cases per traced case ",
            round(secondary_per_traced(results), digits = 2))
    end
end
```

The share of infections stopped, and the reduction in secondary cases, fall quickly as the delay grows. With protection three weeks after the trace nothing is left.

!!! warning "Do not set `leaky_efficacy` and `post_exposure_efficacy` together"
    Where protection is already in place at the exposure, `post_exposure_efficacy` blocks the infection itself. It covers every contact that `leaky_efficacy` would protect, so setting both counts that protection twice. `post_exposure_efficacy` needs an incubation period, set by [`clinical_presentation`](@ref).

!!! warning "Contacts of stopped infections are not traced"
    Under quarantine neither `post_exposure_efficacy` nor `infectiousness_efficacy` has transmission left to block, and `post_exposure_efficacy` can even lower containment. A contact whose infection is stopped never develops symptoms, so they are never isolated and the people they infected earlier are not traced from them. Tracing with `depth = 2` reaches them instead.
