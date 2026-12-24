# ── Dosing rules ─────────────────────────────────────────────────────

"""
    AbstractDosing

How a [`MassVaccination`](@ref) spreads a batch of doses over a group, its
`dosing`. A rule defines [`protected_by_doses`](@ref EpiBranch.protected_by_doses).
"""
abstract type AbstractDosing end

"""
    RandomDosing()

The default [`AbstractDosing`](@ref): each dose goes to a person picked at
random, and protects with probability `all_or_nothing_efficacy * leaky_efficacy` times the
susceptible share.
The number protected comes from one binomial draw, at a cost independent of
the number of doses.
"""
struct RandomDosing <: AbstractDosing end

"""
    EpiBranch.protected_by_doses(rule, rng, doses, leaky_efficacy, susceptibles, vaccinated, size) -> Int

How many of a group's `susceptibles`, out of `size` people, a batch of
`doses` protects under the dosing `rule`, each dose protecting a susceptible it
reaches with probability `leaky_efficacy`, the share a dose protects (`all_or_nothing_efficacy * leaky_efficacy`
of the campaign). `vaccinated` is the number of people the
group's campaigns have already protected. The caller removes the protected from
the susceptibles and adds them to `vaccinated`. A new [`AbstractDosing`](@ref)
defines this method.
"""
function protected_by_doses(
        ::RandomDosing, rng::AbstractRNG, doses::Integer, leaky_efficacy::Real,
        susceptibles::Integer, vaccinated::Integer, size::Integer
    )
    return _protected_among(rng, doses, leaky_efficacy, susceptibles, size)
end

# One binomial draw; `pool` is the weight of everyone a dose can reach.
function _protected_among(rng, doses, leaky_efficacy, susceptibles, pool)
    (doses > 0 && susceptibles > 0 && leaky_efficacy > 0) || return 0
    p = -expm1(doses * log1p(-min(leaky_efficacy / pool, 1.0)))
    return rand(rng, Binomial(susceptibles, p))
end

"""
    SusceptibleDosing()

An [`AbstractDosing`](@ref) that gives every dose to a susceptible; no dose
reaches an infected or already protected person.
"""
struct SusceptibleDosing <: AbstractDosing end

function protected_by_doses(
        ::SusceptibleDosing, rng::AbstractRNG, doses::Integer, leaky_efficacy::Real,
        susceptibles::Integer, vaccinated::Integer, size::Integer
    )
    return _protected_among(rng, doses, leaky_efficacy, susceptibles, susceptibles)
end

"""
    FavourVaccinated(weight)

An [`AbstractDosing`](@ref) in which a person already protected by the
campaigns is `weight` times as likely as anyone else to receive each dose. A
`weight` of 1 is [`RandomDosing`](@ref) and 0 gives no dose to the protected.
"""
struct FavourVaccinated <: AbstractDosing
    weight::Float64
    function FavourVaccinated(weight::Real)
        (isfinite(weight) && weight >= 0) || throw(
            ArgumentError("`weight` must be finite and non-negative, got $weight")
        )
        return new(weight)
    end
end

function protected_by_doses(
        rule::FavourVaccinated, rng::AbstractRNG, doses::Integer, leaky_efficacy::Real,
        susceptibles::Integer, vaccinated::Integer, size::Integer
    )
    pool = size - vaccinated + rule.weight * vaccinated
    return _protected_among(rng, doses, leaky_efficacy, susceptibles, pool)
end

# ── MassVaccination ──────────────────────────────────────────────────

"""
    MassVaccination(; leaky_efficacy, infectiousness_efficacy = 0.0,
                    all_or_nothing_efficacy = 1, eligibility_time, coverage = 1.0, dosing = RandomDosing(),
                    disease_efficacy = (;), delay_to_immunity = 0.0,
                    leaky_waning = nothing, all_or_nothing_duration = Inf,
                    dose_label = :default, effect = nothing)

Vaccinate the population on a schedule, independently of contact tracing.

# Arguments
- `eligibility_time`: the day each person is vaccinated; `Inf` means never. A
  number (everyone on that day), a distribution such as `Exponential(60.0)`
  for a slow random rollout (drawn per person), or a function
  `(rng, ind) -> ...` for an age-stratified or other rule. Reading
  [`vaccine_acceptance`](@ref) here clusters refusal by group: for example
  `(rng, ind) -> ind.state[:vaccine_acceptance] > 0.5 ? 30.0 : Inf` leaves out
  whole groups whose acceptance is at most 0.5, so uptake is
  `P(acceptance > 0.5)`.
- `coverage`: probability that a person eligible at `eligibility_time` is
  actually vaccinated (consent, absence, logistics). Default 1. A number, a
  distribution or a function `(rng, ind) -> ...`, as for
  [`RingVaccination`](@ref)'s `coverage`.
- `dosing`: how a dose budget is spread, an [`AbstractDosing`](@ref)
  (default [`RandomDosing`](@ref)). Read only under
  [`CapacityConstrained`](@ref).
- `leaky_efficacy`, `infectiousness_efficacy`, `delay_to_immunity`,
  `all_or_nothing_duration` and the entries of `disease_efficacy` take the same forms, drawn once per vaccinated person, for
  example an age-dependent protection or immunity taking one to three weeks.
  `all_or_nothing_efficacy` is the share the vaccine protects at all. See
  [`AbstractVaccination`](@ref).
- `leaky_waning`: decline of the leaky protection against infection from the day
  of immunity (see [`AbstractVaccination`](@ref)); matters most when people are
  vaccinated long before exposure. It does not apply to `disease_efficacy`.
- `dose_label`, `effect`: see [`AbstractVaccination`](@ref) and
  [`AbstractVaccineEffect`](@ref). Use two `MassVaccination`s with different
  `dose_label`s for a multi-dose rollout.

On a branching process, the index cases' vaccination days are drawn before
the race starts and each contact's when it is created; everyone counts as
vaccinated if their day is finite. They are protected against an exposure
only if their vaccination day plus `delay_to_immunity` comes before it.

# A dose budget

Under [`CapacityConstrained`](@ref), whose `budget_per_period` is the number
of doses (a [`PerGroup`](@ref) budget gives one type its own), the campaign
gives its doses to the population instead of to each person on their
`eligibility_time`, which is not read. A [`Scheduled`](@ref) window sets
the days. The `dosing` rule decides who receives each dose. A protected person
leaves the susceptibles, as an infected person does, and every later contact is
thinned against those left. On a [`BranchingProcess`](@ref) with a
[`Population`](@ref) the doses are given as the simulation reaches their days,
and no dose is recorded on a person. Without a population or with an unlimited
budget, each person is dosed on their `eligibility_time`.
The count-level path of [`simulate`](@ref) applies a budgeted `MassVaccination`
in the same way. On a model that names its people, such as a network or household
model, the doses are offered on the day set by each person's `eligibility_time`,
and a person already infected by then takes no dose and uses none of the
budget.

# Closed-form offspring distribution

A campaign already complete before the simulation starts (`eligibility_time`
a number with `eligibility_time + delay_to_immunity <= 0`) protects every
case alike, so the effect on the offspring distribution has a closed form:
each secondary case is prevented independently with probability
`coverage * all_or_nothing_efficacy * leaky_efficacy`, and a `NegativeBinomial(R, k)` offspring
distribution becomes
`NegativeBinomial(R * (1 - coverage * all_or_nothing_efficacy * leaky_efficacy), k)` (a `Poisson`
likewise, on its mean). Any other discrete offspring law is thinned through its
generating function, which gives a [`GeneratingFunctionOffspring`](@ref). A
`coverage`, `leaky_efficacy` or `all_or_nothing_efficacy` given as a distribution enters through
its mean, because each person's draw only sets the probability of their own
Bernoulli outcome. `extinction_probability`, `probability_contain`,
`chain_size_distribution` and the other analytical functions use this when
`delay_to_immunity` is a number, `leaky_waning === nothing` and `all_or_nothing_duration`
is `Inf`; a rollout still
under way during the simulation changes each case's exposure to vaccinated
contacts over time, which has no such form, and those functions raise an
error instead.

# Examples

Whole population eligible on day 30:

```julia
MassVaccination(leaky_efficacy = 0.85, eligibility_time = 30.0)
```

Per-individual rollout draws from a distribution, for a vaccine whose
immunity takes one to three weeks to develop:

```julia
MassVaccination(leaky_efficacy = 0.85,
    eligibility_time = Exponential(60.0),
    delay_to_immunity = Uniform(7.0, 21.0))
```

Age-stratified rollout (65+ on day 30, younger on day 90), with
age-dependent protection:

```julia
MassVaccination(
    leaky_efficacy = (rng, ind) -> ind.state[:age] >= 65 ? 0.7 : 0.9,
    eligibility_time = (rng, ind) -> ind.state[:age] >= 65 ? 30.0 : 90.0,
    delay_to_immunity = 14.0,
)
```

Prime-and-boost schedule (two doses with different labels):

```julia
[
    MassVaccination(leaky_efficacy = 0.6,  eligibility_time = 30.0,
        delay_to_immunity = 14.0, dose_label = :prime),
    MassVaccination(leaky_efficacy = 0.9,  eligibility_time = 60.0,
        delay_to_immunity = 14.0, dose_label = :boost),
]
```
"""
struct MassVaccination{V <: AbstractVaccineEffect, T, C, D <: AbstractDosing} <: AbstractVaccination
    effect::V
    eligibility_time::T
    coverage::C
    dosing::D
end

function MassVaccination(;
        eligibility_time, coverage = 1.0, dosing = RandomDosing(), effect = nothing,
        keywords...
    )
    _check_effect_keywords(MassVaccination, (:eligibility_time, :coverage, :dosing), keywords)
    _check_probability(coverage, "coverage")
    _check_not_nan(eligibility_time, "eligibility_time")
    return MassVaccination(
        _effect_from(MassVaccination, effect, keywords), eligibility_time, coverage, dosing
    )
end

vaccine_effect(mv::MassVaccination) = getfield(mv, :effect)

required_fields(::MassVaccination) = Symbol[]

# The per-contact probability a dose of `mv` blocks an exposure, for the
# closed form below: `coverage * all_or_nothing_efficacy * leaky_efficacy`, because a secondary case is
# prevented independently of every other once immunity has already
# developed when the simulation starts. Only then does blocking not depend on
# when, in the simulation, the exposure happens, and the closed form needs
# exactly that; see the "Closed-form offspring distribution" section of
# `MassVaccination`'s docstring.
function _mass_vaccination_block(mv::MassVaccination)
    e_t = mv.eligibility_time
    ready = e_t isa Real && delay_to_immunity(mv) isa Real && e_t + delay_to_immunity(mv) <= 0
    ready && leaky_waning(mv) === nothing && _never_ends(all_or_nothing_duration(mv)) &&
        !_blocks_onward(mv) || throw(
        ArgumentError(
            "MassVaccination has no closed-form effect on the offspring " *
                "distribution unless `eligibility_time` and `delay_to_immunity` are " *
                "numbers with `eligibility_time + delay_to_immunity <= 0` (immunity " *
                "already in place before the simulation starts), `leaky_waning` is " *
                "`nothing`, `all_or_nothing_duration` is `Inf` and " *
                "`infectiousness_efficacy` is 0. Compute the " *
                "quantity from simulated outbreaks, simulate(spec, n), instead."
        )
    )
    return _closed_form_value(mv.coverage) * _closed_form_value(all_or_nothing_efficacy(mv)) *
        _closed_form_value(leaky_efficacy(mv))
end

function _symptomatic_efficacy(v::AbstractVaccination)
    effect = vaccine_effect(v)
    return effect isa VaccineEffect ? get(effect.disease_efficacy, _SYMPTOMATIC, 0.0) : 0.0
end
_no_symptom_efficacy(v::AbstractVaccination) =
    _symptomatic_efficacy(v) isa Real && _symptomatic_efficacy(v) == 0
removes_onsets(v::AbstractVaccination) = !_no_symptom_efficacy(v)

# Probability that a case becomes asymptomatic because of the vaccine: it is
# a person the dose protects with probability c r (1 - e) / (1 - c r e) (such a person
# blocks infection with probability e) and then loses its onset with the
# `symptomatic` entry of `disease_efficacy`. A person the dose does not protect gets
# no symptom protection.
function _breakthrough_symptom_loss(mv::MassVaccination)
    c = _mass_vaccination_block(mv) # also checks the closed form applies
    se = _symptomatic_efficacy(mv)
    se isa Real || se isa Distribution || throw(
        ArgumentError(
            "Isolation's analytic effect needs a number or a distribution for " *
                "the `symptomatic` entry of `disease_efficacy`, not a function of the individual; simulate instead."
        )
    )
    vaccinated = _closed_form_value(mv.coverage) * _closed_form_value(all_or_nothing_efficacy(mv)) *
        (1 - _closed_form_value(leaky_efficacy(mv))) / (1 - c)
    return vaccinated * _closed_form_value(se)
end

analytic_asymptomatic_share(mv::MassVaccination) = _breakthrough_symptom_loss(mv)

function analytic_offspring_effect(mv::MassVaccination, offspring::Union{NegativeBinomial, Poisson})
    return scale_distribution(offspring, 1 - _mass_vaccination_block(mv))
end

function analytic_offspring_effect(mv::MassVaccination, offspring::DiscreteUnivariateDistribution)
    keep = 1 - _mass_vaccination_block(mv)
    return _thinned_offspring(offspring, f -> f(keep))
end

# One block serves the three built-in vaccinations, defined once all exist.
const _EffectVaccination = Union{RingVaccination, GroupVaccination, MassVaccination}
Base.getproperty(v::_EffectVaccination, name::Symbol) = _effect_getproperty(v, name)
Base.propertynames(v::_EffectVaccination, ::Bool = false) = _effect_propertynames(v)
Base.show(io::IO, v::_EffectVaccination) = _show_keywords(io, v)
