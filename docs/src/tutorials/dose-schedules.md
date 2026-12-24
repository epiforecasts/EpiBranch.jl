# Dose schedules and refusal

What happens when not everyone accepts a dose, or a person needs more than one? This page covers refusal that clusters in communities, prime and boost schedules, and campaigns that visit a group several times.

It uses the outbreak model of [Isolation and contact tracing](interventions.md), with its `scenario` helper. The [vaccine effects](vaccine-effects.md) page explains the efficacies, and [Ring vaccination](@ref) explains why ring doses change nothing under `ct`.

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
ct_noquarantine = ContactTracing(probability = 0.7,
    delay = Exponential(1.0), action = FlagOnly())
nothing # hide
```

## Clustered vaccine refusal

If each traced contact decides independently whether to accept a dose, every community ends up with about the same coverage. In practice refusal clusters by household or community.

[`vaccine_acceptance`](@ref) gives each community its own acceptance probability, drawn from a distribution, and everyone in the community shares it. Communities come from [`groups`](@ref): list `groups(...)` before `vaccine_acceptance(...)` in the population characteristics. `coverage` on the dose is the probability a traced contact accepts it, and the function `(rng, ind) -> ind.state[:vaccine_acceptance]` reads each person's community value:

```@example vaccination
community = groups(20)  # 20 communities
acceptance = vaccine_acceptance(propensity = Beta(2, 2))  # mean 0.5, varies by community

rv_clustered = RingVaccination(leaky_efficacy = 0.8,
    coverage = (rng, ind) -> ind.state[:vaccine_acceptance])
rv_independent = RingVaccination(leaky_efficacy = 0.8, coverage = 0.5)
nothing # hide
```

The function below takes each community with at least 5 traced members, in
each simulated outbreak, and records the share of them vaccinated:

```@example vaccination
function coverage_by_community(states)
    out = Float64[]
    for state in states, g in 1:20
        members = filter(individuals(state)) do ind
            is_traced(ind) && get(ind.state, :group, 0) == g
        end
        length(members) >= 5 || continue
        push!(out, count(is_vaccinated, members) / length(members))
    end
    return out
end

rng = StableRNG(42)
clustered = coverage_by_community(simulate(
    scenario([iso, ct, rv_clustered], [clinical, community, acceptance]), 50;
    max_cases = 300, rng = rng))

rng = StableRNG(42)
independent = coverage_by_community(simulate(
    scenario([iso, ct, rv_independent], [clinical, community]), 50;
    max_cases = 300, rng = rng))

share_extreme(x) = count(c -> c < 0.2 || c > 0.8, x) / length(x)
println("Mean community coverage: clustered $(round(mean(clustered), digits=3)), independent $(round(mean(independent), digits=3))")
println("Communities under 20% or over 80% covered: clustered $(round(share_extreme(clustered), digits=3)), independent $(round(share_extreme(independent), digits=3))")
```

Average coverage is about the same either way. Clustering leaves some communities almost fully covered and others almost untouched.

If acceptance is exactly 0 or 1 in each community, as with `(rng, ind) -> Float64(rand(rng, Bernoulli(0.5)))`, each community accepts or refuses as a whole. With a `Beta` distribution, as here, people within a community still decide individually.

A community's acceptance lasts the whole outbreak. Give [`GroupVaccination`](@ref) the same `coverage` function to cluster refusal within the groups it vaccinates. [`MassVaccination`](@ref) has no `coverage`; its `eligibility_time` returns a day instead, and `Inf` means never vaccinated, so `(rng, ind) -> rand(rng) < ind.state[:vaccine_acceptance] ? 30.0 : Inf` vaccinates each person on day 30 with their community's acceptance as the probability.

### Clustered refusal and containment

Under `ct`, ring vaccination cannot change whether an outbreak is contained
(see the warning in [Ring vaccination](@ref)). Measuring the effect of
clustering on containment needs a scenario where vaccination acts. Here tracing does not
quarantine, and `infectiousness_efficacy` reduces a vaccinated contact's own onward
transmission. Every scenario uses the same population characteristics
(`clinical`, `community`, `acceptance`), so vaccination is the only difference
in how they are set up:

```@example vaccination
rv_clustered_onward = RingVaccination(leaky_efficacy = 0.8, infectiousness_efficacy = 0.8,
    coverage = (rng, ind) -> ind.state[:vaccine_acceptance])
rv_independent_onward = RingVaccination(leaky_efficacy = 0.8, infectiousness_efficacy = 0.8,
    coverage = 0.5)

n_outbreaks = 10000
population = [clinical, community, acceptance]
no_vaccination = scenario([iso, ct_noquarantine], population)
clustered_model = scenario([iso, ct_noquarantine, rv_clustered_onward], population)
independent_model = scenario([iso, ct_noquarantine, rv_independent_onward], population)

compare(a, b) = containment_difference(a, b, n_outbreaks;
    max_cases = 200, paired = true, seed = 42, parallel = true)
gain_clustered = compare(clustered_model, no_vaccination)
gain_independent = compare(independent_model, no_vaccination)
clustered_vs_independent = compare(clustered_model, independent_model)

for (label, d) in (("clustered refusal", gain_clustered),
        ("independent refusal", gain_independent))
    println(rpad(label, 20), "containment ", round(d.a, digits = 3),
        " against ", round(d.b, digits = 3), " with no vaccination; gain ",
        round(d.difference, digits = 3), " (MCSE ", round(d.mcse, digits = 3), ")")
end
println("Clustered minus independent: ",
    round(clustered_vs_independent.difference, digits = 3),
    " (MCSE ", round(clustered_vs_independent.mcse, digits = 3), ")")
```

!!! note "Results from a threaded run"
    The output above and the figures below come from a run with more than one thread (for example `julia --threads=auto`). With one thread, `parallel = true` runs the outbreaks one after another and draws different ones, and the printed numbers differ slightly.

Containment is 0.220 under both clustered and independent refusal, against 0.203 with no vaccination. Vaccinating about half the traced contacts gains 0.017 (MCSE 0.003) either way. Clustered minus independent refusal is -0.001 (MCSE 0.001), within the noise: at this number of outbreaks the two kinds of refusal are indistinguishable. To compare any two scenarios in the same way, use [`containment_difference`](@ref) on the two models.

Clustering has little effect here because `groups(20)` puts each person in a community independently of who infected them, so a community's acceptance rarely lines up with the people a case infects. It matters more when communities follow transmission, as households or a contact network do: a community that refuses then keeps transmitting within itself, which can lower containment at the same average coverage.

## Multi-dose schedules

For prime and boost (or longer) schedules, list one `MassVaccination` or
`RingVaccination` per dose, each with its own `dose_label`. A dose protects
against an exposure only if its protection has started by then. `:prime` and
`:boost` are labels; the leading colon makes them Julia symbols.

```@example vaccination
prime = MassVaccination(leaky_efficacy = 0.6, eligibility_time = 30.0,
    delay_to_immunity = 14.0, dose_label = :prime)
boost = MassVaccination(leaky_efficacy = 0.5, eligibility_time = 60.0,
    delay_to_immunity = 14.0, dose_label = :boost)

rng = StableRNG(42)
results = simulate(scenario([prime, boost]), 200; max_cases = 500, rng = rng)
println("Two-dose rollout: $(round(containment_probability(results).proportion, digits=3))")
```

This is the baseline again, for the same reason: the prime protects from day
44 and the boost from day 74, by which time the outbreak has reached the cap.

!!! warning "Enter the protection each dose adds"
    Doses protect independently: an exposure is blocked unless every dose
    whose protection has started fails to block it. With protections `e1` and
    `e2`, overall protection is `1 - (1 - e1) * (1 - e2)`. The boost's
    `leaky_efficacy` is therefore the protection it adds among people the prime
    left unprotected. For 60% protection after one dose and 80% after two,
    set the prime to 0.6 and the boost to `(0.8 - 0.6) / (1 - 0.6) = 0.5`,
    as above. Setting the boost to 0.8 would give 92% overall.

`is_vaccinated(ind; dose_label = :boost)` tells whether a person had a given
dose, and [`linelist`](@ref) has one date column per dose, such as
`date_vaccination_prime` and `date_immunity_boost`.

### Two doses in a ring

Ring doses are given at the trace. A second dose sets `dose_delay`, the days
from the trace to that dose, and names the dose it follows with
`requires_dose`. Only contacts who have had the earlier dose by the time the
later one is due receive it. The boost's `coverage` is then the share
retained between doses. List each dose after the dose it requires; listing a
boost before its prime is an error.

```@example vaccination
prime_ring = RingVaccination(leaky_efficacy = 0.6, delay_to_immunity = 21.0,
    coverage = 0.8, dose_label = :prime)
boost_ring = RingVaccination(leaky_efficacy = 0.5, dose_delay = 28.0,
    delay_to_immunity = 14.0, coverage = 0.9,
    requires_dose = :prime, dose_label = :boost)

rng = StableRNG(42)
results = simulate(scenario([iso, ct, prime_ring, boost_ring]), 200;
    max_cases = 500, rng = rng)
println("Two-dose ring: $(round(containment_probability(results).proportion, digits=3))")
```

A boost four to six weeks after the trace uses a distribution, `dose_delay = Uniform(28.0, 42.0)`, drawn when the dose is scheduled. `delay_to_immunity`, `infectiousness_efficacy` and `post_exposure_efficacy` also take a distribution or a function of the individual, each drawn once per contact when the dose is given. If a contact is traced again at an earlier time, `dose_delay` is drawn again, and the dose moves only if the new date is earlier than the recorded one, and `delay_to_immunity` is then drawn again.

The mean number of each dose per simulated outbreak shows what the second dose costs:

```@example vaccination
doses(label) = mean(count(i -> is_vaccinated(i; dose_label = label), individuals(s))
    for s in results)
println("Primed: $(round(doses(:prime), digits = 1)), ",
    "boosted: $(round(doses(:boost), digits = 1))")
```

A later dose is recorded when it falls due, even if the contact was infected in the meantime, so the boost count is of doses scheduled.

Under this tracing neither dose changes the outbreak: no ring member is infected after being traced (see the warning in [Ring vaccination](@ref)). Even under tracing that starts at onset, infections follow the trace within days, and both doses here start protecting weeks later (see [Delay to immunity](@ref)). Setting both efficacies to zero gives the same containment. Removing the boost and re-running is not a controlled comparison either: the runs use different random draws, and their containment can differ by chance in either direction (see the note on comparing many replicates in [Ring vaccination](@ref)).

## Repeat campaign visits

[`GroupVaccination`](@ref) vaccinates every member of a group, such as a
household or community, once a case in it is detected (lab-confirmed by
default), `dose_delay` days later. A campaign that visits each group several
times, and reaches a person missed on one visit on a later one, can be set up
with its `coverage` and `dose_delay`. People who refuse outright are a
separate population characteristic.

With three visits, each reaching a willing person with probability `c`, the
probabilities that the first, second and third visit is the first to reach
them are `c`, `(1-c)*c` and `(1-c)^2*c`. Their sum is the probability of
ever being reached, and the coverage among willing people. Rescaled to sum to
one, they give the distribution of the delay from the group's trigger to the
visit that reaches them:

```@example vaccination
visit_times = [0.0, 7.0, 14.0]
reach_per_visit = 0.6
first_reached = [reach_per_visit * (1 - reach_per_visit)^(i - 1)
                 for i in eachindex(visit_times)]
campaign_reach = sum(first_reached)
visit_delay = DiscreteNonParametric(visit_times, first_reached ./ campaign_reach)

# Each person's willingness is drawn once, when they are created, and stored
# as :willing; it is separate from whether a visit reaches them.
prob_willing = 0.9
willingness = (rng, ind) -> (ind.state[:willing] = rand(rng) < prob_willing)
repeated_campaign = GroupVaccination(leaky_efficacy = 0.8,
    coverage = (rng, ind) -> ind.state[:willing] ? campaign_reach : 0.0,
    dose_delay = visit_delay)

campaign_model = ModelSpec(BranchingProcess(Poisson(2.0), Exponential(5.0));
    attributes = [clinical, groups(3), willingness],
    interventions = [Isolation(delay = Exponential(1.0), duration = Inf),
        repeated_campaign])

println("Reached among willing people: $(round(campaign_reach, digits = 3)); ",
    "expected overall coverage: $(round(prob_willing * campaign_reach, digits = 3))")
```

Overall coverage is the share willing times the share of willing people reached. A run delivers close to these, up to sampling noise:

```@example vaccination
campaign_runs = simulate(campaign_model, 200; max_cases = 300, rng = StableRNG(42))
people = [ind for s in campaign_runs for ind in individuals(s)]
willing_people = filter(ind -> get(ind.state, :willing, false), people)
println("Measured: among willing people ",
    round(count(is_vaccinated, willing_people) / length(willing_people), digits = 3),
    ", overall ", round(count(is_vaccinated, people) / length(people), digits = 3))
```

A person with `:willing == false` refuses throughout the campaign, and a
willing person left unvaccinated was never reached. For a reach probability
of zero, use `coverage = 0.0` directly. A single visit gives the usual
campaign with one opportunity. Use a different `dose_label` for another
dose; willingness can be shared across doses, as here, or stored separately
for each.

!!! note "Limitations of this campaign recipe"
    Each person's eventual dose and its date are decided once, and visits are not simulated one by one. The campaign cannot respond to limited team capacity or to how the outbreak develops, and failed visits are not recorded. Visits reach people independently, with a fixed probability.

