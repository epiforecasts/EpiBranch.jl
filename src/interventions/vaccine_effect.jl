"""
Parent type of the vaccination interventions: [`RingVaccination`](@ref)
(traced contacts), [`GroupVaccination`](@ref) (everyone in a case's group)
and [`MassVaccination`](@ref) (the population on a schedule). They differ in
who is vaccinated and when; the dose's effects are the same for all three and are set by these keywords (collected in a [`VaccineEffect`](@ref)):

| Effect | What it does | Keyword |
|:-------|:-------------|:--------|
| Leaky protection | Reduction in the per-exposure probability of infection, for a person the vaccine protects, once immune | `leaky_efficacy` |
| Against infectiousness | Probability that each onward transmission of a vaccinated case is blocked, once immune, whether or not the vaccine protected them against infection | `infectiousness_efficacy` |
| All-or-nothing protection | Share of vaccinated people the vaccine protects at all | `all_or_nothing_efficacy` |
| Delay | Days from vaccination to immunity | `delay_to_immunity` |
| Leaky waning | Fraction of `leaky_efficacy` left a given number of days after immunity | `leaky_waning` |
| All-or-nothing duration | How long a protected person stays protected | `all_or_nothing_duration` |
| Against disease | Reduction in the probability of reaching a state of the progression, given infection | `disease_efficacy` |
| Dose name | Tells doses of a multi-dose schedule apart | `dose_label` |

For extension authors: a new vaccination subtype decides eligibility and
nothing else. It holds a [`VaccineEffect`](@ref), or an effect of your own
(see [`AbstractVaccineEffect`](@ref)), and returns it from
[`vaccine_effect`](@ref EpiBranch.vaccine_effect), the only route shared code
takes to those parameters, and it shares the [`competing_risk`](@ref) that
blocks a vaccinated contact's infection once their immunity has developed. An
effect that only some vaccinations have, such as `RingVaccination`'s
`post_exposure_efficacy`, stays on the type that has it and draws its per-dose
value in the `record_effect_draws!` hook.

[`RingVaccination`](@ref) adds one effect on an infection a contact already
has: `post_exposure_efficacy` (stopping the infection).

`leaky_efficacy`, `infectiousness_efficacy`, `delay_to_immunity`, `all_or_nothing_duration` and each entry of
`disease_efficacy` take a number, a distribution or a function of the random
number generator and the individual, `(rng, ind) -> ...`. A distribution or
function is drawn once per vaccinated person when the dose is given, so the
same person keeps the same protection and immunity delay against every
exposure. The likelihoods integrate over a `Distribution`; a function has no
law to integrate and is refused there.

# Leaky and all-or-nothing protection

`all_or_nothing_efficacy` (default 1) is the share of vaccinated people the vaccine protects at all. Whether it protects a person is drawn first, once per dose, and applies to every effect of the dose. A person it does not protect gets no protection against infection or disease, and, for [`RingVaccination`](@ref), no post-exposure protection either. `post_exposure_efficacy` is read as the protection among people it protects. `infectiousness_efficacy` is not: it applies to every vaccinated case.

`leaky_efficacy` is the reduction in the probability that an exposure infects a person the vaccine protects: each exposure is blocked independently with this probability from the person's immunity date on. The protection at time `dt` after immunity is `leaky_efficacy * leaky_waning(dt)`, and it ends at the draw of `all_or_nothing_duration`. A leaky vaccine has `all_or_nothing_efficacy = 1` and `leaky_efficacy < 1`: everyone vaccinated is partly protected. An all-or-nothing vaccine has `leaky_efficacy = 1` and `all_or_nothing_efficacy < 1`: some are fully protected and the rest not at all. With both below 1 the vaccine lies between the two. A person the vaccine does not protect gets nothing, although some models leave those people partly protected.

# Against infection, infectiousness and disease

A dose can act on three things, each with its own parameter: the vaccinated person's own infection (`leaky_efficacy`), the infections they cause once infected (`infectiousness_efficacy`) and the course of their disease (`disease_efficacy`). `infectiousness_efficacy` (default 0) is the probability that each onward transmission of a vaccinated case is blocked, from their immunity date on. It applies to every vaccinated case, including people the vaccine did not protect against infection, as efficacy for infectiousness is defined and measured: secondary attack rates from vaccinated cases compared with those from unvaccinated cases, over all vaccinated cases. It is scaled by `leaky_waning` as `leaky_efficacy` is, and `all_or_nothing_duration` does not end it. The built-in effect takes each efficacy as its own value, so a vaccine can stop infection without reducing infectiousness, or the reverse. Protection against infectiousness that depends on the strength of a person's response needs a custom effect, which can also tie the three to a shared quantity (see [`AbstractVaccineEffect`](@ref)).

A vaccine with protection that varies between people, such as a per-exposure protection of `1 - x` with `x ~ Beta(a, b)`, takes the `Distribution` as `leaky_efficacy` and can then be simulated and fitted. A vaccine with parts that develop after different delays is a custom effect (see [`AbstractVaccineEffect`](@ref)).

!!! note "Leaky and all-or-nothing vaccines differ only with repeated exposure"
    In a branching process each contact is a separate person exposed once,
    so a leaky vaccine and an all-or-nothing one with the same measured effect
    give the same infection probability per contact (though not the same random
    draws). They differ in the mass-action, household and network models, where
    a person can be exposed more than once: a fully protected person stays
    protected against every exposure, while a leaky vaccine is worn down by
    repeated exposure.

# Disease

`disease_efficacy` is a `NamedTuple` keyed by the states of the progression,
for example `(symptomatic = 0.5, admitted = 0.8, died = 0.9)`. Each
entry is the reduction, given infection, in the probability of reaching that
state. It applies to whichever transition leads into the state: a
[`Transition`](@ref) to `state`, [`Hospitalisation`](@ref) (state `:admitted`),
[`Death`](@ref) (`:died`) or [`Reporting`](@ref) (`:reported`). The transition's
`probability` is multiplied by `1 - efficacy` when the person is immune by the
time the transition starts (its `from` time) and the vaccine protects them. A
person the vaccine does not protect, the `1 - all_or_nothing_efficacy` share,
gets no protection against disease either. The progression does not read
the vaccine; the vaccine names the states it protects against.

`symptomatic` is the exception that names no transition. It is the probability
that a vaccinated person who is infected, whose onset would fall once their
immunity has developed, and who would have had symptoms, stays asymptomatic. It
is applied when the case's symptom status is read, so [`is_asymptomatic`](@ref)
and [`onset_time`](@ref) reflect it whether the dose came before or after the
person's attributes were drawn, and anything triggered by onset, such as
[`Isolation`](@ref) with `SymptomaticOnly` or [`ContactTracing`](@ref) with
`OnSymptomOnset`, sees fewer symptomatic cases among the vaccinated. A person
already drawn as asymptomatic stays so.

`disease_efficacy` acts on top of the protection against infection: it is the
reduction among those who are infected. A reported efficacy against
hospitalisation or death usually includes both. If the reported efficacy
against a state is `E` and the efficacy against infection is `E_inf`, the entry
to give is `1 - (1 - E) / (1 - E_inf)`: with `E = 0.9` and `E_inf = 0.6`, `0.75`.

A state that the progression never produces is not checked when the vaccine is
built, because the vaccine does not see the progression. Such an entry protects
against nothing, so check the spelling against the progression.

# Waning and duration

`leaky_waning` is a function of the days `dt` since the person became immune,
giving the fraction of `leaky_efficacy` left (`dt = 0` at immunity), or
`nothing` (default) for constant protection. It multiplies `leaky_efficacy`
(and `infectiousness_efficacy`, and, for [`RingVaccination`](@ref),
`post_exposure_efficacy`) at each exposure, scaling each person's own drawn
protection from their own immunity date. It matters most when vaccination comes
long before exposure. Post-exposure protection acts at the moment of immunity
and so uses `leaky_waning(0)`. `leaky_waning` does not apply to
`disease_efficacy`.

`all_or_nothing_duration` (default `Inf`) is a distribution of how long the
protection lasts. Each person the vaccine protects draws from it once, and has
no protection against infection or infectiousness from that many days after immunity.
The two can be set together: a protected person's protection is
`leaky_efficacy * leaky_waning(dt)` until their draw has passed.

# Multi-dose schedules

Give each dose its own `dose_label` (default `:default`), for example
`:prime` and `:boost`. Each dose then has its own vaccination record and
wanes from its own immunity date. The doses act independently, so an
exposure gets through all of them with probability `prod(1 - eff_i * w_i)`,
where `eff_i` is dose `i`'s protection and `w_i` the fraction it retains: a
prime at 0.6 and a boost at 0.7, both at full strength, together prevent
0.88 of exposures. [`is_vaccinated`](@ref) reports the dose with the default
label; pass its `dose_label` keyword to check another.
"""
abstract type AbstractVaccination <: AbstractIntervention end

"""
    AbstractVaccineEffect

Parent type of what a vaccine dose does to the person who receives it.
[`VaccineEffect`](@ref) is the built-in subtype, and
[`MassVaccination`](@ref), [`RingVaccination`](@ref) and
[`GroupVaccination`](@ref) take any subtype through their `effect` keyword.

A new effect defines two hooks, and the built-in effect is written with the
same two:

- [`EpiBranch.draw_protection`](@ref)`(effect, rng, ind)`: what is drawn for a
  person when the dose is given. Whatever it returns is stored on the person and
  handed back to the next hook.
- [`EpiBranch.blocked_probability`](@ref)`(effect, draw, dt)`: the probability
  that an exposure a time `dt` after the dose is blocked, given that draw.

Three optional hooks have defaults: [`EpiBranch.immunity_delay`](@ref)`(effect, draw)`,
the days from the dose to immunity (default 0, which is what
[`immunity_time`](@ref) reads), [`EpiBranch.blocked_onward_probability`](@ref)`(effect, draw, dt)`,
the probability that an onward transmission by the vaccinated person is blocked
(default 0), and [`EpiBranch.disease_protection`](@ref)`(effect, draw)`, the
effect on disease (default none). `dose_label(effect)` names the dose
(default `:default`). To fit the effect with a likelihood, add a method of
[`EpiBranch.susceptibility_components`](@ref) for it. The extending guide has a
worked examples, a vaccine whose all-or-nothing part starts on day 14 and
leaky part on day 7, and one whose antibody titre drives the protection against
infection, infectiousness and disease.
"""
abstract type AbstractVaccineEffect end

"""
    EpiBranch.draw_protection(effect::AbstractVaccineEffect, rng, ind)

What is drawn for the person `ind` when a dose with this effect is given: any
value, kept on the person under the dose and passed back as `draw` to
[`blocked_probability`](@ref EpiBranch.blocked_probability) at each exposure.
Draw everything that is random per person here, once, so that the person keeps
the same protection against every exposure. For the built-in
[`VaccineEffect`](@ref) it is the person's protection status, leaky efficacy,
infectiousness efficacy, duration of protection, immunity delay and disease
efficacies.
"""
function draw_protection end

"""
    EpiBranch.blocked_probability(effect::AbstractVaccineEffect, draw, dt)

The probability that an exposure a time `dt` (days) after the dose is blocked,
for a person whose [`draw_protection`](@ref EpiBranch.draw_protection) was
`draw`. `dt` can be negative for an exposure before the dose, which no vaccine
blocks. The engine calls it for each exposure of a vaccinated person.
"""
function blocked_probability end

"""
    EpiBranch.immunity_delay(effect::AbstractVaccineEffect, draw) -> Real

Days from the dose to the person's immunity, given their `draw`. Default 0.
The dose time plus this is recorded as [`immunity_time`](@ref), which a
natural-history step reads to decide whether the dose's protection against
disease has begun.
"""
immunity_delay(::AbstractVaccineEffect, draw) = 0.0

"""
    EpiBranch.blocked_onward_probability(effect::AbstractVaccineEffect, draw, dt) -> Real

The probability that an onward transmission by a vaccinated person, a time `dt`
(days) after their dose, is blocked, for a person whose
[`draw_protection`](@ref EpiBranch.draw_protection) was `draw`. It is the
counterpart of [`blocked_probability`](@ref EpiBranch.blocked_probability) for
the person as infector, and the engine calls it for each transmission they would
make. Default 0, no effect on infectiousness. `dt` can be negative for a
transmission before the dose, which no vaccine blocks.
"""
blocked_onward_probability(::AbstractVaccineEffect, draw, dt) = 0.0

"""
    EpiBranch.disease_protection(effect::AbstractVaccineEffect, draw) -> NamedTuple

The reduction in the probability of reaching each state of the progression,
given infection, for a person with this `draw`, keyed by state, as
`disease_efficacy` is for [`VaccineEffect`](@ref). It applies from the person's
immunity time. Default: an empty `NamedTuple`.
"""
disease_protection(::AbstractVaccineEffect, draw) = (;)

"""
    dose_label(effect::AbstractVaccineEffect) -> Symbol

The name of the dose, so several doses can be told apart. Default `:default`.
"""
dose_label(::AbstractVaccineEffect) = :default

"""
    VaccineEffect(; leaky_efficacy, infectiousness_efficacy = 0.0,
        all_or_nothing_efficacy = 1, delay_to_immunity = 0.0, leaky_waning = nothing, all_or_nothing_duration = Inf,
        disease_efficacy = (;), dose_label = :default)

The built-in [`AbstractVaccineEffect`](@ref): the effects of a vaccine dose
shared by every vaccination intervention, the same whoever receives it and
whenever it is given. The built-in vaccinations take these as keywords and
build the `VaccineEffect` themselves; build one directly only when writing a
new vaccination intervention (see [A custom vaccination](@ref)).

- `leaky_efficacy`: the reduction in the probability that an exposure infects a
  person the vaccine protects. Each exposure is blocked independently with this
  probability once immune, scaled by `leaky_waning`.
- `infectiousness_efficacy`: the probability that each onward transmission of a
  vaccinated case is blocked, once immune (default 0). It applies to every
  vaccinated case, including people the vaccine did not protect against
  infection. A number, a distribution or a function, drawn once per person, and
  scaled by `leaky_waning`; `all_or_nothing_duration` does not end it.
- `all_or_nothing_efficacy`: the share of vaccinated people the vaccine protects
  at all, a number in [0, 1] (default 1). Whether it protects a person is drawn
  first, once per dose, and applies to every effect of the dose: a person it
  does not protect gets no protection against infection or disease and, for [`RingVaccination`](@ref), no post-exposure protection. In the
  pairwise likelihoods, weight `all_or_nothing_efficacy` goes on the protected
  components and `1 - all_or_nothing_efficacy` on no protection.
- `delay_to_immunity`: days from vaccination to immunity (default 0).
- `leaky_waning`: a function of days since immunity giving the fraction of
  `leaky_efficacy` left, or `nothing` (default) for constant protection.
- `all_or_nothing_duration`: how long a protected person stays protected, a
  number, a distribution or a function, drawn once per person (default `Inf`,
  protection does not end). It is measured from immunity.
- `disease_efficacy`: a `NamedTuple` of reductions, given infection, in the
  probability of reaching each named state of the progression (default none),
  such as `(symptomatic = 0.5, died = 0.9)`. See [`AbstractVaccination`](@ref).
- `dose_label`: name of the dose, so several doses can be told apart
  (default `:default`).

The efficacy a trial reports combines the two kinds of protection and depends on how it is measured. At the start of follow-up, the hazard of infection among the vaccinated is `1 - all_or_nothing_efficacy * leaky_efficacy` times that among the unvaccinated. For an all-or-nothing vaccine, the reduction in the attack rate equals `all_or_nothing_efficacy`. With `leaky_efficacy < 1` it is smaller for people exposed more often, and it falls over longer follow-up and at higher transmission. The kind of vaccine can rarely be measured, but models of the two can predict quite different epidemics for the same reported efficacy. Compare results under both where the choice matters.

See [`AbstractVaccination`](@ref) for how the effects combine.
"""
struct VaccineEffect{L, I, LW, A <: Real, AD, DS <: NamedTuple, D} <: AbstractVaccineEffect
    leaky_efficacy::L
    infectiousness_efficacy::I
    leaky_waning::LW
    all_or_nothing_efficacy::A
    all_or_nothing_duration::AD
    disease_efficacy::DS
    delay_to_immunity::D
    dose_label::Symbol
end

# An AD number at a bound compares by the sign of its derivative, so a bound is
# tested on the value alone, with a margin below the smallest step it could
# take outside the interval.
_in_unit_interval(x::Union{AbstractFloat, Integer, Rational}) = 0 <= x <= 1
_in_unit_interval(x::Real) = -floatmin(Float64) <= x <= 1 + eps(Float64)

# Keywords the effect once had, with what replaced them, so that an old call
# fails with the new name rather than as an unknown keyword.
const _RENAMED_EFFECT_KEYWORDS = (
    efficacy = "`leaky_efficacy` (the reduction in the per-exposure probability of infection); an all-or-nothing vaccine with share `e` is `all_or_nothing_efficacy = e, leaky_efficacy = 1`",
    per_exposure_efficacy = "`leaky_efficacy`",
    take = "`all_or_nothing_efficacy`",
    response = "`all_or_nothing_efficacy`",
    waning = "`leaky_waning` (and `all_or_nothing_duration` for protection that ends)",
    onward_efficacy = "`infectiousness_efficacy`, which every vaccination takes (it is no longer a `RingVaccination` keyword)",
    mode = "`effect`, an `AbstractVaccineEffect` (the built-in effect has no modes)",
    severity_efficacy = "`disease_efficacy`, a `NamedTuple` keyed by state, such as `(died = 0.5,)`",
    symptom_efficacy = "`disease_efficacy = (symptomatic = ...,)`",
)

function _check_disease_efficacy(disease_efficacy)
    disease_efficacy isa NamedTuple || throw(
        ArgumentError(
            "`disease_efficacy` must be a NamedTuple keyed by state, such as " *
                "`(symptomatic = 0.5, died = 0.9)`, got $(typeof(disease_efficacy))"
        )
    )
    for (state, value) in pairs(disease_efficacy)
        value isa Real && !_in_unit_interval(value) && throw(
            ArgumentError("`disease_efficacy.$state` must lie in [0, 1], got $value")
        )
    end
    return nothing
end

# A number must be a probability; a distribution or function is drawn per person.
function _check_efficacy(x::Real, name)
    _in_unit_interval(x) || throw(ArgumentError("`$name` must lie in [0, 1], got $x"))
    return nothing
end
_check_efficacy(x, name) = nothing

_check_duration(::Real, name) = nothing
function _check_duration(x::Union{AbstractFloat, Integer, Rational}, name)
    x >= 0 || throw(ArgumentError("`$name` must not be negative, got $x"))
    return nothing
end
function _check_duration(d::Distribution, name)
    lo = _support_bound(minimum, d)
    (lo === nothing || lo >= 0) || throw(
        ArgumentError("`$name` must have non-negative support, got $d")
    )
    return nothing
end
_check_duration(_, name) = nothing

function VaccineEffect(;
        leaky_efficacy = nothing, infectiousness_efficacy = 0.0, leaky_waning = nothing,
        all_or_nothing_efficacy = 1,
        all_or_nothing_duration = Inf, disease_efficacy = (;),
        delay_to_immunity = 0.0, dose_label = :default, kwargs...
    )
    for name in keys(kwargs)
        hint = get(_RENAMED_EFFECT_KEYWORDS, name, nothing)
        hint === nothing && throw(
            ArgumentError(
                "VaccineEffect has no keyword argument `$name`. It takes `leaky_efficacy`, " *
                    "`infectiousness_efficacy`, `all_or_nothing_efficacy`, `delay_to_immunity`, `leaky_waning`, " *
                    "`all_or_nothing_duration`, `disease_efficacy` and `dose_label`."
            )
        )
        throw(ArgumentError("`$name` is now $hint."))
    end
    leaky_efficacy === nothing && throw(UndefKeywordError(:leaky_efficacy))
    _check_efficacy(leaky_efficacy, "leaky_efficacy")
    _check_efficacy(infectiousness_efficacy, "infectiousness_efficacy")
    _check_not_nan(delay_to_immunity, "delay_to_immunity")
    all_or_nothing_efficacy isa Real || throw(
        ArgumentError(
            "`all_or_nothing_efficacy` must be a number in [0, 1], got " *
                "$(typeof(all_or_nothing_efficacy)); a distribution or function is not supported"
        )
    )
    _in_unit_interval(all_or_nothing_efficacy) || throw(
        ArgumentError(
            "`all_or_nothing_efficacy` must lie in [0, 1], got $all_or_nothing_efficacy"
        )
    )
    _check_duration(all_or_nothing_duration, "all_or_nothing_duration")
    _check_disease_efficacy(disease_efficacy)
    return VaccineEffect(
        leaky_efficacy, infectiousness_efficacy, leaky_waning, all_or_nothing_efficacy,
        all_or_nothing_duration,
        disease_efficacy, delay_to_immunity, dose_label
    )
end

dose_label(e::VaccineEffect) = e.dose_label

"""
    vaccine_effect(v::AbstractVaccination) -> AbstractVaccineEffect

The [`AbstractVaccineEffect`](@ref) of a vaccination (a [`VaccineEffect`](@ref)
for the built-in ones): what its dose does. Every vaccination intervention
defines this, and the package reads protection, delay and dose label through
it.
"""
function vaccine_effect end

# The accessors below read the built-in effect. A vaccination holding an effect
# of your own has no such parameters, and asking for one names the effect.
function _builtin_effect(v::AbstractVaccination, name)
    effect = vaccine_effect(v)
    effect isa VaccineEffect && return effect
    throw(
        ArgumentError(
            "`$name` is a parameter of `VaccineEffect`, but this " *
                "$(nameof(typeof(v))) holds a $(nameof(typeof(effect))); a path " *
                "that reads it needs the built-in effect"
        )
    )
end

"""Reduction in the per-exposure probability of infection of a person the
vaccination protects, as given to [`VaccineEffect`](@ref): the probability that
each exposure is blocked."""
leaky_efficacy(v::AbstractVaccination) = _builtin_effect(v, :leaky_efficacy).leaky_efficacy

"""Probability that each onward transmission of a vaccinated case is blocked,
for every vaccinated case, including those the vaccination did not protect
against infection, and unaffected by `all_or_nothing_duration`, as given to [`VaccineEffect`](@ref): a number, a
distribution or a function, drawn once per person when the dose is given."""
infectiousness_efficacy(v::AbstractVaccination) =
    _builtin_effect(v, :infectiousness_efficacy).infectiousness_efficacy

"""Share of vaccinated people the vaccination protects at all, as given to
[`VaccineEffect`](@ref)."""
all_or_nothing_efficacy(v::AbstractVaccination) =
    _builtin_effect(v, :all_or_nothing_efficacy).all_or_nothing_efficacy

"""How long a protected person stays protected, as given to
[`VaccineEffect`](@ref): a number, a distribution or a function, drawn once per
person when the dose is given. `Inf` if protection does not end."""
all_or_nothing_duration(v::AbstractVaccination) =
    _builtin_effect(v, :all_or_nothing_duration).all_or_nothing_duration

"""The dose's `disease_efficacy` as given to [`VaccineEffect`](@ref): a
`NamedTuple` keyed by state. The accessor for an individual,
[`disease_efficacy(ind, state)`](@ref), returns the value drawn for that
person."""
disease_efficacy(v::AbstractVaccination) = _builtin_effect(v, :disease_efficacy).disease_efficacy

"""Days from vaccination to immunity, as given to [`VaccineEffect`](@ref): a
number, a distribution or a function. A distribution or function is drawn once
per person when the dose is given."""
delay_to_immunity(v::AbstractVaccination) = _builtin_effect(v, :delay_to_immunity).delay_to_immunity

"""The dose's `leaky_waning` function (fraction of `leaky_efficacy` left `dt`
days after immunity), or `nothing` if protection does not wane. See
[`AbstractVaccination`](@ref)."""
leaky_waning(v::AbstractVaccination) = _leaky_waning(vaccine_effect(v))
_leaky_waning(e::VaccineEffect) = e.leaky_waning
_leaky_waning(::AbstractVaccineEffect) = nothing

"""
    required_dose(vaccination)

The prerequisite of `vaccination`: `nothing` (the default), the `Symbol` name
of a dose the person must already have, or a rule of your own read by
[`has_required_dose`](@ref EpiBranch.has_required_dose).
"""
required_dose(::AbstractVaccination) = nothing

"""
    has_required_dose(rule, ind, vacc_t) -> Bool

Whether `ind` meets the dose prerequisite `rule` by time `vacc_t`. A `Symbol`
is met by a dose of that name given by `vacc_t`, and `nothing` always. Define
a method for a rule of your own.
"""
has_required_dose(::Nothing, ind, vacc_t) = true
function has_required_dose(label::Symbol, ind, vacc_t)
    required_t = get(ind.state, _vaccination_time_key(label), Inf)
    return isfinite(required_t) && required_t <= vacc_t
end

"""
    required_dose_labels(rule) -> Tuple

The dose labels that the prerequisite `rule` reads. Each must be given earlier
in the intervention stack. A rule of your own must define a method. There is
no default, because a default would let the check be skipped.
"""
required_dose_labels(::Nothing) = ()
required_dose_labels(label::Symbol) = (label,)
required_dose_labels(rule) = throw(
    ArgumentError(
        "`requires_dose` rule of type $(typeof(rule)) needs a method of " *
            "`EpiBranch.required_dose_labels` naming the doses it reads"
    )
)

"""Name of the dose (for example `:prime` or `:boost`), so several doses can
be told apart. Each person's record of the dose is stored under keys that include the name (`:vaccinated_prime`, `:vaccination_time_prime` and so on); the
default `:default` uses the plain keys (`:vaccinated`, `:vaccination_time`,
`:vaccine_draw`, `:immunity_time`, `:disease_efficacy`)."""
dose_label(v::AbstractVaccination) = dose_label(vaccine_effect(v))

# The built-in vaccinations expose the effect parameters as properties
# (`rv.leaky_efficacy`) next to their own fields, matching the keywords their
# constructors take, and `show` prints those keywords. Both are derived from
# the fields, so a parameter added to `VaccineEffect` or to one vaccination
# type appears without further edits. The keyword constructors pass their
# effect keywords on to `VaccineEffect` for the same reason, checking them
# first, which reports a misspelt keyword against the vaccination the caller
# named.
const _VACCINE_EFFECT_FIELDS = fieldnames(VaccineEffect)

function _effect_getproperty(v, name::Symbol)
    if name in _VACCINE_EFFECT_FIELDS
        return getfield(getfield(v, :effect), name)
    end
    return getfield(v, name)
end

_effect_propertynames(v) = (fieldnames(typeof(v))..., _VACCINE_EFFECT_FIELDS...)

function _show_keywords(io::IO, v)
    own = filter(!=(:effect), fieldnames(typeof(v)))
    effect = getfield(v, :effect)
    print(io, nameof(typeof(v)), "(")
    names = effect isa VaccineEffect ? (_VACCINE_EFFECT_FIELDS..., own...) : (:effect, own...)
    for (i, name) in enumerate(names)
        i > 1 && print(io, ", ")
        print(io, name, " = ")
        show(io, name === :effect ? effect : getproperty(v, name))
    end
    return print(io, ")")
end

# The effect keywords a vaccination's own constructor does not name are passed
# on to `VaccineEffect`, whose error for an unknown keyword would name a type
# the caller never wrote. Checking them here reports the vaccination and the
# keywords it takes instead.
function _check_effect_keywords(T, own, effect)
    for name in keys(effect)
        name in _VACCINE_EFFECT_FIELDS && continue
        hint = get(_RENAMED_EFFECT_KEYWORDS, name, nothing)
        hint === nothing || throw(ArgumentError("`$name` is now $hint."))
        throw(
            ArgumentError(
                "$T has no keyword argument `$name`. It takes " *
                    join(
                    string.("`", (own..., :effect, _VACCINE_EFFECT_FIELDS...), "`"),
                    ", "
                ) * "."
            )
        )
    end
    return nothing
end

# The effect a built-in vaccination holds: the one passed as `effect`, or one
# built from the effect keywords. Giving both would leave the keywords unread.
function _effect_from(T, effect, keywords)
    effect === nothing && return VaccineEffect(; keywords...)
    isempty(keywords) || throw(
        ArgumentError(
            "$T was given an `effect` and the effect keywords " *
                "$(join(string.("`", keys(keywords), "`"), ", ")); put them in the effect"
        )
    )
    effect isa AbstractVaccineEffect || throw(
        ArgumentError(
            "`effect` must be an AbstractVaccineEffect, got $(typeof(effect))"
        )
    )
    return effect
end

# Each per-dose key is its base name, with the dose label appended unless it
# is `:default`.
_labelled_key(base::Symbol, label::Symbol) =
    label === :default ? base : Symbol(base, "_", label)

_vaccinated_key(label::Symbol) = _labelled_key(:vaccinated, label)
_vaccination_time_key(label::Symbol) = _labelled_key(:vaccination_time, label)
_vaccine_efficacy_key(label::Symbol) = _labelled_key(:vaccine_efficacy, label)
_vaccine_draw_key(label::Symbol) = _labelled_key(:vaccine_draw, label)
_post_exposure_efficacy_key(label::Symbol) = _labelled_key(:post_exposure_efficacy, label)
_coverage_declined_key(label::Symbol) = _labelled_key(:coverage_declined, label)
_immunity_time_key(label::Symbol) = _labelled_key(:immunity_time, label)
_disease_efficacy_key(label::Symbol) = _labelled_key(:disease_efficacy, label)
_symptom_protection_key(label::Symbol) = _labelled_key(:symptom_protection_time, label)

# Time dose `label` was given to `ind`, or `nothing` if it has not been.
function _dose_time(label::Symbol, ind)
    get(ind.state, _vaccinated_key(label), false) || return nothing
    vacc_t = get(ind.state, _vaccination_time_key(label), Inf)
    return isfinite(vacc_t) ? vacc_t : nothing
end

# Fraction of a dose's protection still in force `dt` after immunity develops.
_retained(::Nothing, dt) = 1.0
_retained(w, dt) = w(dt)

# Block probability of a dose whose immunity develops at `imm_t`, given as
# `block(retained)`, a function of the fraction of protection retained. Without
# waning the fraction stays at 1 and the block is a fixed number. With waning it
# is read at the exposure under evaluation: the engine sets
# `contact.infection_time` to that transmission time before resolving competing
# risks (`_resolve!`), so the closure reads it fresh for every edge.
_waned_block(block, ::Nothing, imm_t) = block(1.0)
function _waned_block(block, w, imm_t)
    return (rng, parent, contact, state) -> block(w(contact.infection_time - imm_t))
end

"""Time at which `ind`'s immunity from dose `v`, given at `vacc_t`, develops.
A scalar `delay_to_immunity` is the same for everyone and is added to
`vacc_t` directly; a varying one was drawn when the dose was given and is
read back from the stored `:immunity_time`, or `Inf` if nothing was stored."""
function _immunity_time(v::AbstractVaccination, ind, vacc_t)
    return _immunity_time(vaccine_effect(v), ind, vacc_t)
end
function _immunity_time(e::VaccineEffect, ind, vacc_t)
    return _immunity_time(e.delay_to_immunity, e.dose_label, ind, vacc_t)
end
function _immunity_time(e::AbstractVaccineEffect, ind, vacc_t)
    return get(ind.state, _immunity_time_key(dose_label(e)), Inf)
end
_immunity_time(delay::Real, label, ind, vacc_t) = vacc_t + delay
function _immunity_time(delay, label, ind, vacc_t)
    return get(ind.state, _immunity_time_key(label), Inf)
end

"""
    dose_value(x, key, label, ind)

Read a per-dose effect `x` for `ind`: a scalar `x` is the same for every
individual and is read straight off the vaccination, with no dictionary
lookup and no per-contact state (so no extra line-list column, and a `Dual`
reaches its reader with its derivative intact); a `Distribution` or
`Function` was drawn once when the dose was given, via [`store_draw!`](@ref),
and that stored draw is read back here. `key(label)` names the per-contact
state the varying branch reads, e.g. [`RingVaccination`](@ref)'s
`post_exposure_efficacy`. For an effect only some
vaccinations have, call this from a [`record_effect_draws!`](@ref) method.

A person the vaccine does not protect (see `all_or_nothing_efficacy` on
[`VaccineEffect`](@ref)) reads 0, so an effect written outside the package
needs no check of its own.
"""
dose_value(x::Real, key, label, ind) = x * _protected(label, ind)
dose_value(x, key, label, ind) = get(ind.state, key(label), 0.0) * _protected(label, ind)

"""
    store_draw!(x, key, label, ind, rng)

Draw and store a per-dose effect `x` for `ind` under `key(label)`, the
counterpart [`dose_value`](@ref) reads back: a scalar `x` needs no draw and
stores nothing, because [`dose_value`](@ref) reads it straight off the
vaccination; a `Distribution` or `Function` is sampled once, here, and the
result stored on `ind.state`. Call this from a [`record_effect_draws!`](@ref)
method for an effect only some vaccinations have.
"""
store_draw!(x::Real, key, label, ind, rng) = nothing
function store_draw!(x, key, label, ind, rng)
    ind.state[key(label)] = sample_value(x, rng, ind)
    return nothing
end

"""Whether `x` could resolve to a positive value for some individual. A
`Real` answers for everyone and a `Distribution` answers from its support.
A function, or a distribution whose support cannot be read, is taken to be
possibly positive: that costs a risk being built, never protection. The
per-individual draw is what gates the risk at use time."""
_maybe_positive(x::Real) = x > 0.0
function _maybe_positive(d::Distribution)
    hi = _support_bound(maximum, d)
    return hi === nothing || hi > 0
end
_maybe_positive(x) = true
