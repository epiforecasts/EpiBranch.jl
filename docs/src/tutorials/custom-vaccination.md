# Custom vaccination

This page is for a vaccination the built-in ones do not cover: a campaign aimed at a group of your own, or a vaccine with protection that does not fit the [`VaccineEffect`](@ref) parameters. It assumes the [guide to writing an intervention](writing-interventions.md).

A new vaccination differs from the built-in ones in whom it reaches and when.
What a dose does once given (`leaky_efficacy`, `all_or_nothing_efficacy`,
`disease_efficacy`, `delay_to_immunity` and `dose_label`, among others) is
described by a [`VaccineEffect`](@ref), or by an effect of your own (see [A
custom vaccine effect](@ref)), which every [`AbstractVaccination`](@ref) holds. A new
vaccination type stores one and returns it from `EpiBranch.vaccine_effect`; the
rest of the vaccination code reads these parameters only through that method.
The new type then gets, without further code:

- `initialise_individual!`, which records every person as unvaccinated
  (`:vaccinated` and `:vaccination_time`, named after the `dose_label`) unless
  a population characteristic already recorded a dose, such as one from an
  earlier campaign;
- `competing_risk`, the reduced susceptibility described in
  [`AbstractVaccination`](@ref);
- the checks on dose schedules made when a `ModelSpec` is built, so a later
  [`RingVaccination`](@ref) can name its dose in `requires_dose`.

A prerequisite other than a single named dose, such as "either of two primes",
is a type of your own passed as `requires_dose`. Define
`EpiBranch.has_required_dose(rule, ind, vacc_t)` to say whether `ind` meets
it by `vacc_t`, and `EpiBranch.required_dose_labels(rule)` to return the doses
the rule reads. The model uses the labels to check the order of the stack.

```julia
struct EitherDose
    first::Symbol
    second::Symbol
end
EpiBranch.has_required_dose(r::EitherDose, ind, t) =
    EpiBranch.has_required_dose(r.first, ind, t) || EpiBranch.has_required_dose(r.second, ind, t)
EpiBranch.required_dose_labels(r::EitherDose) = (r.first, r.second)
```

It adds an `intervention_actions` method choosing whom to vaccinate and when,
returning one `EpiBranch.dose_action(v, ind, time)` for each person it will
dose. That is the same action protocol the built-in vaccinations use, so
[`Scheduled`](@ref) wraps your vaccination as it wraps a
[`MassVaccination`](@ref), and [`CapacityConstrained`](@ref) does once the type
defines the two keys described in [Capacity limits](@ref). The simulation puts
the actions through those limits itself. A dose
admitted this way writes the per-dose values listed in [Individual state and
reserved keys](@ref) and draws what the effect draws for that person (for a
[`VaccineEffect`](@ref), `leaky_efficacy`, `disease_efficacy` and
`delay_to_immunity`), whether they were given as numbers,
distributions or functions.

Here a campaign on day 10 reaches everyone aged 60 or over. `kwargs...` passes
any further keywords on, as `...` does in R:

```@example interventions_dev
using EpiBranch
using Distributions
using StableRNGs

struct OlderAdultVaccination{V <: VaccineEffect, B} <: AbstractVaccination
    effect::V
    min_age::Int
    campaign_time::Float64
    booster_uptake::B
end

function OlderAdultVaccination(; min_age, campaign_time, booster_uptake = 0.0,
        kwargs...)
    OlderAdultVaccination(VaccineEffect(; kwargs...), min_age, campaign_time,
        booster_uptake)
end

EpiBranch.vaccine_effect(v::OlderAdultVaccination) = v.effect
EpiBranch.required_fields(::OlderAdultVaccination) = [:age]

function EpiBranch.intervention_actions(v::OlderAdultVaccination, state, candidates)
    actions = EpiBranch.InterventionAction[]
    for ind in candidates
        ind.state[:age] >= v.min_age || continue
        push!(actions, EpiBranch.dose_action(v, ind, v.campaign_time))
    end
    return actions
end

older = OlderAdultVaccination(min_age = 60, campaign_time = 10.0,
    leaky_efficacy = 0.8, delay_to_immunity = 14.0)
older_model = ModelSpec(BranchingProcess(NegBin(2.5, 0.16), Exponential(5.0));
    interventions = [older], attributes = demographics())
older_results = simulate(older_model, 50; max_cases = 200, rng = StableRNG(1))
n_people = sum(s -> length(individuals(s)), older_results)
n_vaccinated = sum(s -> count(is_vaccinated, individuals(s)), older_results)
(vaccinated = n_vaccinated, people = n_people)
```

Only contacts aged 60 or over are vaccinated, and the vaccinated make up a
minority of the people in these outbreaks.

Passing the keywords on to `VaccineEffect` lets the constructor take the same
effect keywords as the built-in vaccinations. A parameter describing what a
dose does belongs in `VaccineEffect`, where every vaccination gains it at once;
a parameter describing whom a dose reaches belongs on the new type.

An effect only your vaccination has is a field of the type (`booster_uptake`
above). Its per-dose draw is recorded by a method of
`EpiBranch.record_effect_draws!`, which every dose calls. `RingVaccination`
records `post_exposure_efficacy` that way:

```julia
_booster_uptake_key(label) = Symbol("booster_uptake_", label)

function EpiBranch.record_effect_draws!(v::OlderAdultVaccination, contact, label, rng)
    EpiBranch.store_draw!(v.booster_uptake, _booster_uptake_key, label, contact, rng)
    return nothing
end
```

For a number, `store_draw!` stores nothing and `EpiBranch.dose_value` reads
the value from the vaccination itself; for a distribution or a function it
stores the draw.

## A custom vaccine effect

[`VaccineEffect`](@ref) is the built-in [`AbstractVaccineEffect`](@ref). A vaccine with protection that does not fit its parameters needs an effect type of its own, which any of [`MassVaccination`](@ref), [`RingVaccination`](@ref) and [`GroupVaccination`](@ref) takes through `effect`. It defines two hooks, and the built-in effect is written with the same two:

- [`EpiBranch.draw_protection`](@ref)`(effect, rng, ind)` returns what is drawn for a person when the dose is given. It is stored on the person and handed to the second hook, so draw everything random per person here, once.
- [`EpiBranch.blocked_probability`](@ref)`(effect, draw, dt)` returns the probability that an exposure `dt` days after the dose is blocked, given that draw.

Three more have defaults: [`EpiBranch.immunity_delay`](@ref)`(effect, draw)`, the days from the dose to the immunity time that [`immunity_time`](@ref) reads (default 0), [`EpiBranch.blocked_onward_probability`](@ref)`(effect, draw, dt)`, the probability that an onward transmission `dt` days after the dose is blocked (default 0), and [`EpiBranch.disease_protection`](@ref)`(effect, draw)`, the protection against states of the progression (default none).

A dose can act on three things: the vaccinated person's own infection, the infections they go on to cause, and the course of their disease. The built-in [`VaccineEffect`](@ref) sets each with its own parameter (`leaky_efficacy`, `infectiousness_efficacy` and `disease_efficacy`), and each takes its own value. `infectiousness_efficacy` applies to every vaccinated case, whether or not the vaccine protected them against infection. An effect of your own can tie them to one per-person quantity, as in this example, where they come from an antibody titre. Each person draws a peak titre at dosing, here from a `LogNormal`. The titre halves every `half_life` days, and each effect has its own dose-response on the current titre, `titre / (titre + k)`, with its own half-saturation constant `k`: `protective` for an exposure, `onward` for an onward transmission, and one for each state of `disease`. A constant of `Inf` gives no effect:

```@example interventions_dev
struct TitreEffect{D <: Distribution, S <: NamedTuple} <: AbstractVaccineEffect
    peak::D
    half_life::Float64
    protective::Float64
    onward::Float64
    disease::S
end

function TitreEffect(peak, half_life, protective; onward = Inf, disease = (;))
    return TitreEffect(peak, half_life, protective, Float64(onward), disease)
end

response(titre, k) = titre / (titre + k)
titre_at(e::TitreEffect, peak, dt) = peak * 2.0^(-dt / e.half_life)
titre_protection(e::TitreEffect, peak, dt) = response(titre_at(e, peak, dt), e.protective)

# The peak titre of this person, drawn once when the dose is given.
EpiBranch.draw_protection(e::TitreEffect, rng, ind) = rand(rng, e.peak)

# Against infection: an exposure `dt` days after the dose.
EpiBranch.blocked_probability(e::TitreEffect, peak, dt) = titre_protection(e, peak, dt)

# Against infectiousness: an onward transmission `dt` days after the dose.
function EpiBranch.blocked_onward_probability(e::TitreEffect, peak, dt)
    return response(titre_at(e, peak, dt), e.onward)
end

# Against disease: the reduction in the probability of reaching each state of
# the progression, from the person's peak titre.
EpiBranch.disease_protection(e::TitreEffect, peak) = map(k -> response(peak, k), e.disease)
```

One person's titre then sets all three. For the same titre, the protection against infection, against infectiousness and against disease differ, because each has its own half-saturation constant:

```@example interventions_dev
all_three = TitreEffect(
    LogNormal(0.0, 0.5), 30.0, 1.0; onward = 3.0, disease = (admitted = 0.5, died = 0.2)
)
[
    (
            peak = peak,
            infection = round(EpiBranch.blocked_probability(all_three, peak, 0.0), digits = 2),
            infectiousness = round(EpiBranch.blocked_onward_probability(all_three, peak, 0.0), digits = 2),
            disease = map(x -> round(x, digits = 2), EpiBranch.disease_protection(all_three, peak)),
        )
        for peak in (0.5, 1.0, 4.0)
]
```

The shape of the dose-response and the spread of the peaks set the kind of vaccine. With a steep dose-response and a wide spread of peaks, a person is either well above the protective titre or well below it, and the vaccine is close to all-or-nothing. With a shallow dose-response and a narrow spread, everyone has about the same partial protection, and the vaccine is close to leaky. Because each person decays from their own peak, the share protected and the degree of protection wane together.

Everyone is vaccinated on day 0, and each contact is exposed once, a fixed number of days later. A contact is blocked by their own protection against infection or by their infector's protection against infectiousness. The share blocked is shown for each effect alone and for both together, and it falls as the titre decays:

```@example interventions_dev
titre = TitreEffect(LogNormal(0.0, 0.5), 30.0, 1.0)
onward_titre = TitreEffect(LogNormal(0.0, 0.5), 30.0, Inf; onward = 1.0)
both_titre = TitreEffect(LogNormal(0.0, 0.5), 30.0, 1.0; onward = 1.0)

function share_blocked(effect, days)
    model = ModelSpec(
        BranchingProcess(Poisson(2.0), Dirac(days));
        interventions = [MassVaccination(effect = effect, eligibility_time = 0.0)]
    )
    n = 3000
    state = simulate(
        model; n_initial = n, rng = StableRNG(3), stopping_rules = [MaxGenerations(1)]
    )
    contacts = count(ind -> ind.parent_id != 0, individuals(state))
    return round(1 - (state.cumulative_cases - n) / contacts, digits = 2)
end
[
    days => (
            infection = share_blocked(titre, days),
            infectiousness = share_blocked(onward_titre, days),
            both = share_blocked(both_titre, days),
        )
        for days in (5.0, 30.0, 90.0)
]
```

To fit the effect with a likelihood, add a method of [`EpiBranch.susceptibility_components`](@ref) for it. It returns the same protection as a mixture over the draw, written as hazard scalings from the immunity time recorded at the dose. The peak here is continuous, so the mixture is a grid of its quantiles, each with equal weight and a scaling with factor `dt -> 1 - protection` that follows the titre for that peak. The block also defines `infectiousness_scaling`, explained after it:

```@example interventions_dev
function EpiBranch.susceptibility_components(e::TitreEffect, host; n = 100)
    τ = get(host.state, :immunity_time, Inf)
    isfinite(τ) || return nothing
    return ntuple(n) do i
        peak = quantile(e.peak, (i - 0.5) / n)
        (1 / n) => EpiBranch.HazardScaling(τ, dt -> 1 - titre_protection(e, peak, dt))
    end
end

function EpiBranch.infectiousness_scaling(e::TitreEffect, host)
    isinf(e.onward) || throw(
        ArgumentError("a titre's effect on infectiousness is shared by every infectee")
    )
    return nothing
end

clinical_hh = clinical_presentation(incubation_period = Dirac(0.0))
household_model(effect) = ModelSpec(
    HouseholdProcess(fill(6, 100), Exponential(10.0));
    attributes = clinical_hh,
    progression = [Transition(:recovered; delay = 40.0, terminal = true)],
    interventions = [
        ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), FlagOnly()),
        RingVaccination(effect = effect)
    ]
)
outbreak = household_model(titre)
state = simulate(outbreak; rng = StableRNG(1))
data = household_infections(state, outbreak)
no_protection = TitreEffect(LogNormal(-20.0, 0.5), 30.0, 1.0)
(
    simulated = round(loglikelihood(data, outbreak), digits = 1),
    without_vaccine_effect = round(loglikelihood(data, household_model(no_protection)), digits = 1),
)
```

The simulated protection scores better than none. Without a method of `susceptibility_components` the likelihood refuses the effect with an error naming the method to add.

The effect on infectiousness has its own method, [`EpiBranch.infectiousness_scaling`](@ref)`(effect, host)`, which returns the [`EpiBranch.HazardScaling`](@ref) of the hazard the person exerts on everyone else. An effect that defines `blocked_onward_probability` has to define it too, or the likelihood refuses it. A titre with a response on infectiousness cannot be fitted, because a person's peak is shared by everyone they could infect and the likelihood cannot sum over it one susceptible at a time. The method above accepts a titre with no response on infectiousness and refuses one with a response, which can be simulated but not fitted.

## Protection that varies between people

The built-in effect takes a `Distribution` for `leaky_efficacy` and for `all_or_nothing_duration`, drawn once per person, and the likelihood integrates over it. A vaccine with per-exposure protection `1 - x`, where `x ~ Beta(0.27, 0.49)`, is `leaky_efficacy = Beta(0.49, 0.27)`, the law of `1 - x`, which is a number between 0 and 1 for each person. The [vaccination tutorial](vaccination.md) simulates it. It can then be fitted: [`pairwise_surv_loglik`](@ref) and `loglikelihood(data, model)` integrate over the Beta law by quadrature, and ForwardDiff differentiates the result in its parameters. A function `(rng, ind) -> ...` can be simulated but not fitted, since it has no law to integrate.
