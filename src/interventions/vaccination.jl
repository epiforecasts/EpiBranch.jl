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

A vaccine whose protection varies between people, such as a per-exposure protection of `1 - x` with `x ~ Beta(a, b)`, takes the `Distribution` as `leaky_efficacy` and can then be simulated and fitted. A vaccine whose parts develop after different delays is a custom effect (see [`AbstractVaccineEffect`](@ref)).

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
stores nothing, since [`dose_value`](@ref) reads it straight off the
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

# ── The built-in effect's draw ───────────────────────────────────────

# What `VaccineEffect` draws for a person: whether the vaccine protects them
# (a `Bool`, or the number a StochasticAD pass keeps its derivative through),
# their leaky and infectiousness efficacies, how long protection lasts after
# immunity, the days to immunity, and the drawn entries of `disease_efficacy`.
struct VaccineDraw{P, L, I, T, D, R <: NamedTuple}
    protected::P
    leaky::L
    infectious::I
    duration::T
    delay::D
    disease::R
end

# Whether a dose protects a person, as a number to multiply by: 1 or `true` if
# it does, 0 or `false` otherwise. A dose that protects everyone records
# nothing, so a person with no draw is protected. The draw is multiplied in
# rather than branched on, because a StochasticAD pass cannot branch on it and
# must keep its derivative.
function _protected(label, ind)
    draw = get(ind.state, _vaccine_draw_key(label), nothing)
    return draw isa VaccineDraw ? draw.protected : true
end

_draw_duration(x::Real, rng, ind) = x
_draw_duration(x, rng, ind) = _sample_time(x, rng, ind)

function draw_protection(e::VaccineEffect, rng, ind)
    p = e.all_or_nothing_efficacy
    protected = p >= 1 || _take_draw(rng, p)
    leaky = sample_value(e.leaky_efficacy, rng, ind)
    delay = _sample_time(e.delay_to_immunity, rng, ind)
    duration = _draw_duration(e.all_or_nothing_duration, rng, ind)
    disease = map(x -> sample_value(x, rng, ind), e.disease_efficacy)
    infectious = sample_value(e.infectiousness_efficacy, rng, ind)
    return VaccineDraw(protected, leaky, infectious, duration, delay, disease)
end

# The protection `level` (leaky or infectiousness efficacy) gives `dt` after the
# dose: waned from immunity, and none before immunity or once the person's
# protection has ended.
function _protection_at(e::VaccineEffect, draw::VaccineDraw, level, dt)
    since_immunity = dt - draw.delay
    protection = draw.protected * level * _retained(e.leaky_waning, since_immunity)
    (since_immunity < 0 || since_immunity >= draw.duration) && return zero(protection)
    return protection
end

blocked_probability(e::VaccineEffect, draw::VaccineDraw, dt) =
    _protection_at(e, draw, draw.leaky, dt)

# Infectiousness protection applies to every vaccinated case once immune,
# whether or not the vaccine protected them against infection, and is not
# ended by `all_or_nothing_duration`: it is the reduction in onward
# transmission over all vaccinated cases.
function blocked_onward_probability(e::VaccineEffect, draw::VaccineDraw, dt)
    since_immunity = dt - draw.delay
    protection = draw.infectious * _retained(e.leaky_waning, since_immunity)
    since_immunity < 0 && return zero(protection)
    return protection
end

immunity_delay(::VaccineEffect, draw::VaccineDraw) = draw.delay

function disease_protection(::VaccineEffect, draw::VaccineDraw)
    return map(x -> x * draw.protected, draw.disease)
end

# A draw of a dose recorded before the run, from the protection its attributes
# gave the person, with the delay to its immunity time. The protection is
# `leaky` in full, because a person already vaccinated is protected until
# something below says otherwise.
function _recorded_draw(e::VaccineEffect, ind, label)
    eff = get(ind.state, _vaccine_efficacy_key(label), nothing)
    eff === nothing && return nothing
    vacc_t = get(ind.state, _vaccination_time_key(label), Inf)
    imm_t = get(ind.state, _immunity_time_key(label), nothing)
    delay = if imm_t isa Real && isfinite(vacc_t)
        imm_t - vacc_t
    else
        e.delay_to_immunity isa Real ? e.delay_to_immunity : 0.0
    end
    infectious = e.infectiousness_efficacy isa Real ? e.infectiousness_efficacy : 0.0
    return VaccineDraw(true, eff, infectious, Inf, delay, (;))
end

# The draw of dose `label` for `ind`: the one stored when the dose was given,
# or for a dose recorded by hand, one built from its recorded protection. A
# person with neither has no dose to act.
function _dose_draw(effect, ind, label)
    draw = get(ind.state, _vaccine_draw_key(label), nothing)
    draw === nothing || return draw
    return _recorded_draw(effect, ind, label)
end
_recorded_draw(::AbstractVaccineEffect, ind, label) = nothing

"""Record a person as not yet vaccinated with this dose, unless the model's
`attributes` already gave them the dose (for example from a campaign before the
simulation starts), in which case that dose and its date are kept.

With `all_or_nothing_efficacy < 1`, whether the dose protects is drawn first,
for every such earlier dose. For a dose that does not protect, the recorded
protection becomes 0, and so do the infectiousness and disease protection and,
for [`RingVaccination`](@ref), the post-exposure protection. A finite
`all_or_nothing_duration` is drawn for such a dose in the same way. An earlier
dose is read as `leaky_efficacy` recorded under `:vaccine_efficacy`."""
function initialise_individual!(v::AbstractVaccination, individual, state)
    label = dose_label(v)
    get!(individual.state, _vaccinated_key(label), false)
    get!(individual.state, _vaccination_time_key(label), Inf)
    _initialise_prior_dose!(vaccine_effect(v), individual, label, state)
    return nothing
end

_initialise_prior_dose!(::AbstractVaccineEffect, individual, label, state) = nothing
function _initialise_prior_dose!(e::VaccineEffect, individual, label, state)
    get(individual.state, _vaccinated_key(label), false) || return nothing
    haskey(individual.state, _vaccine_draw_key(label)) && return nothing
    draw = _recorded_draw(e, individual, label)
    draw === nothing && return nothing
    p = e.all_or_nothing_efficacy
    finite_duration = !(e.all_or_nothing_duration isa Real && isinf(e.all_or_nothing_duration))
    (p < 1 || finite_duration) || return nothing
    rng = stream(state.rng, individual.id, (:prior_dose, label))
    protected = p >= 1 || _take_draw(rng, p)
    duration = _draw_duration(e.all_or_nothing_duration, rng, individual)
    individual.state[_vaccine_draw_key(label)] =
        VaccineDraw(protected, draw.leaky, draw.infectious, duration, draw.delay, (;))
    protected || _make_unprotected!(individual, label)
    return nothing
end

# A person the dose does not protect has none of the dose's effects. The state
# keys a dose recorded before the run may not have are left absent, so a dose
# that gave no such effect stays as it was.
function _make_unprotected!(ind, label)
    ladder = get(ind.state, _disease_efficacy_key(label), nothing)
    if ladder isa NamedTuple
        ind.state[_disease_efficacy_key(label)] = map(zero, ladder)
        _refresh_disease_protection!(ind)
    end
    if haskey(ind.state, _symptom_protection_key(label))
        delete!(ind.state, _symptom_protection_key(label))
        _refresh_symptom_protection!(ind)
    end
    return nothing
end

"""Susceptibility-side risk: blocks the parent → contact transmission
iff this dose has been administered to the contact and the contact's
vaccine-induced immunity has developed by their transmission time.

A dose must *precede* the exposure it blocks. Under default tracing a
contact is traced once its infector has been isolated, and that isolation
already blocks every later exposure. For a ring dose this risk therefore
applies only where a contact can still be infected after its trace: under
leaky isolation, when tracing starts at the infector's symptom onset,
or in a `depth > 1` ring passing through members who keep transmitting
after they are traced. For a dose acting on an infection the contact
already has, see `post_exposure_efficacy` on
[`RingVaccination`](@ref)."""
function _susceptibility_risk(v::AbstractVaccination, contact)
    effect = vaccine_effect(v)
    vacc_t = _dose_time(dose_label(effect), contact)
    vacc_t === nothing && return nothing
    draw = _dose_draw(effect, contact, dose_label(effect))
    draw === nothing && return nothing
    return _exposure_risk(effect, draw, v, contact, vacc_t)
end

# An effect of your own reads its hook at each exposure: the block is a function
# of the time since the dose, evaluated at the exposure under evaluation (see
# `_waned_block`). It applies from the dose, so the hook decides what it does
# before the effect develops.
function _exposure_risk(effect::AbstractVaccineEffect, draw, v, contact, vacc_t)
    return Risk(
        event_time = vacc_t,
        block_probability = (rng, parent, contact, state) ->
        blocked_probability(effect, draw, contact.infection_time - vacc_t)
    )
end

# The built-in effect takes the same hook, but where nothing changes over time
# (no waning, no end to protection) the block is the one number the hook gives
# once immune, which lets the engine see a certain block for what it is.
function _exposure_risk(effect::VaccineEffect, draw::VaccineDraw, v, contact, vacc_t)
    eff = draw.protected * draw.leaky
    # A zero-protection dose can never block, and the engine skips such a risk.
    # Returning nothing keeps it out of the returned tuple, so the recommended
    # post-exposure-only setup (`leaky_efficacy = 0.0`) does not build and discard a
    # risk for every contact.
    eff <= 0 && return nothing
    imm_t = _immunity_time(v, contact, vacc_t)
    if effect.leaky_waning === nothing && _never_ends(draw.duration)
        return Risk(event_time = imm_t, block_probability = eff)
    end
    return Risk(
        event_time = imm_t,
        block_probability = (rng, parent, contact, state) ->
        blocked_probability(effect, draw, contact.infection_time - vacc_t)
    )
end

_never_ends(duration::Real) = isinf(duration)
_never_ends(duration) = false

# Onward-infectiousness risk: blocks the parent → contact transmission when
# this dose has been given to the *parent*, at the parent's own transmission
# time, from the parent's immunity on. The effect's
# `blocked_onward_probability` reads that time as it reads an exposure's.
function _onward_risk(v::AbstractVaccination, parent, contact)
    # A community introduction has no infector within the population, so
    # vaccination cannot reduce its source's onward transmission.
    parent === contact && return nothing
    effect = vaccine_effect(v)
    label = dose_label(effect)
    vacc_t = _dose_time(label, parent)
    vacc_t === nothing && return nothing
    draw = _dose_draw(effect, parent, label)
    draw === nothing && return nothing
    return _onward_exposure_risk(effect, draw, v, parent, vacc_t)
end

function _onward_exposure_risk(effect::AbstractVaccineEffect, draw, v, parent, vacc_t)
    return Risk(
        event_time = vacc_t,
        block_probability = (rng, parent, contact, state) ->
        blocked_onward_probability(effect, draw, contact.infection_time - vacc_t)
    )
end

# As for the exposure side, a built-in effect with nothing changing over time is
# one number once immune, and a person with no infectiousness protection builds no risk.
function _onward_exposure_risk(effect::VaccineEffect, draw::VaccineDraw, v, parent, vacc_t)
    eff = draw.infectious
    eff <= 0 && return nothing
    imm_t = _immunity_time(v, parent, vacc_t)
    if effect.leaky_waning === nothing
        return Risk(event_time = imm_t, block_probability = eff)
    end
    return Risk(
        event_time = imm_t,
        block_probability = (rng, parent, contact, state) ->
        blocked_onward_probability(effect, draw, contact.infection_time - vacc_t)
    )
end

# Whether a dose of `iv` ends its protection after a time: the count-level
# path applies each dose for good, so it refuses one that does.
_protection_ends(::AbstractIntervention) = false
function _protection_ends(v::AbstractVaccination)
    effect = vaccine_effect(v)
    return effect isa VaccineEffect && !_never_ends(effect.all_or_nothing_duration)
end

function competing_risk(v::AbstractVaccination, parent, contact, state)
    return _combine_risks(_susceptibility_risk(v, contact), _onward_risk(v, parent, contact))
end

_combine_risks(exposure, ::Nothing) = exposure
_combine_risks(::Nothing, onward) = onward
_combine_risks(::Nothing, ::Nothing) = nothing
_combine_risks(exposure, onward) = (exposure, onward)

# Whether a dose of `iv` blocks onward transmission. The count-level path
# applies a dose to susceptibility alone and refuses a dose that does.
_blocks_onward(::AbstractIntervention) = false
function _blocks_onward(v::AbstractVaccination)
    effect = vaccine_effect(v)
    return !(effect isa VaccineEffect && _is_zero(effect.infectiousness_efficacy))
end
_is_zero(x::Union{AbstractFloat, Integer, Rational}) = x == 0
_is_zero(x) = false

# Helper for concrete subtypes: write per-dose state on a contact at
# vaccination time. The effect draws what is random per person once, here,
# rather than inside `competing_risk`, so a given individual's protection and
# immunity time are the same against every exposure it faces. Storing the
# resulting immunity time also lets a clinical transition check it without
# reaching for the vaccination object, which it never sees.
#
# Whether the vaccine protects is drawn first inside the effect, and a person
# it does not protect gets none of the dose's effects. Each is multiplied by the
# draw, not branched on, so that a StochasticAD pass differentiates the draw
# itself, without a continuous relaxation of it that would reintroduce leaky
# semantics.
function _record_vaccination!(v::AbstractVaccination, contact, vacc_t, rng; symptoms = true)
    effect = vaccine_effect(v)
    label = dose_label(effect)
    rng = stream(rng, contact.id, (:vaccination, label))
    contact.state[_vaccinated_key(label)] = true
    contact.state[_vaccination_time_key(label)] = vacc_t
    draw = draw_protection(effect, rng, contact)
    contact.state[_vaccine_draw_key(label)] = draw
    contact.state[_immunity_time_key(label)] = vacc_t + immunity_delay(effect, draw)
    ladder = disease_protection(effect, draw)
    # A dose to a settled contact draws no symptom protection, to leave their
    # case unchanged.
    symptoms || (ladder = Base.structdiff(ladder, NamedTuple{(_SYMPTOMATIC,)}))
    _record_disease_protection!(contact, label, ladder, rng)
    record_effect_draws!(v, contact, label, rng)
    return nothing
end

# Whether the vaccine takes is a Bernoulli draw. The StochasticAD extension
# records it as a decision of the run.
_take_draw(rng, p) = rand(rng, Bernoulli(p))

# The state a rung of `disease_efficacy` other than `symptomatic` is kept in:
# one record per dose, and a combined entry that the transitions read.
const _SYMPTOMATIC = :symptomatic

# Keeps the dose's disease protection. The `symptomatic` rung is drawn once,
# when the dose is given, and keeps the day from which it prevents symptoms.
# Whether it applies to a case is decided where the case's symptom status is
# read (`is_asymptomatic`), so it holds whichever of the dose, the person's
# attributes and the infection was settled first. A dose with no such effect
# draws nothing, which leaves the random stream of existing runs unchanged.
function _record_disease_protection!(contact, label, ladder::NamedTuple, rng)
    p = get(ladder, _SYMPTOMATIC, 0.0)
    if p > 0 && _draw_below(rng, p)
        contact.state[_symptom_protection_key(label)] = contact.state[_immunity_time_key(label)]
    else
        delete!(contact.state, _symptom_protection_key(label))
    end
    _refresh_symptom_protection!(contact)
    if isempty(ladder)
        delete!(contact.state, _disease_efficacy_key(label))
    else
        contact.state[_disease_efficacy_key(label)] = ladder
    end
    _refresh_disease_protection!(contact)
    return nothing
end

"""
    record_effect_draws!(v::AbstractVaccination, contact, label, rng)

Hook called by `_record_vaccination!` after it draws the shared effects
(`leaky_efficacy`, `disease_efficacy`, `delay_to_immunity`) to draw and store any
further per-dose effect a vaccination type has of its own, such as
[`RingVaccination`](@ref)'s `post_exposure_efficacy`. The
default does nothing. A method typically calls [`store_draw!`](@ref) for each
such effect; see the Extending guide for a worked example.
"""
record_effect_draws!(::AbstractVaccination, contact, label, rng) = nothing

# ── RingVaccination ──────────────────────────────────────────────────

"""
    RingVaccination(; leaky_efficacy, infectiousness_efficacy = 0.0,
                    all_or_nothing_efficacy = 1, coverage = 1.0,
                    delay_to_immunity = 0.0, post_exposure_efficacy = 0.0,
                    disease_efficacy = (;), eligibility_window = Inf,
                    dose_delay = 0.0, requires_dose = nothing,
                    leaky_waning = nothing, all_or_nothing_duration = Inf,
                    dose_label = :default, effect = nothing)

Vaccinate the contacts found by [`ContactTracing`](@ref) (ring vaccination),
including post-exposure prophylaxis (PEP, as in
[pepbp](https://github.com/sophiemeakin/pepbp)). Needs `ContactTracing`
among the interventions.

# Examples
```julia
# Ring vaccination of contacts and contacts of contacts
[ContactTracing(OnSymptomOnset(), 0.8, Exponential(1.0), Quarantine(duration = 7.0); depth = 2),
 RingVaccination(leaky_efficacy = 0.9, delay_to_immunity = 10.0, coverage = 0.8)]

# Post-exposure prophylaxis: a dose that takes effect before onset
# stops the infection with probability 0.6
RingVaccination(leaky_efficacy = 0.0, post_exposure_efficacy = 0.6)
```

# Arguments
- `leaky_efficacy`, `infectiousness_efficacy`, `all_or_nothing_efficacy`: the
  reduction in the probability that each later exposure of the vaccinated contact
  infects them, the probability that each onward transmission by the vaccinated
  contact is blocked once immune (default 0), and the share of contacts the
  vaccine protects at all (see [`AbstractVaccination`](@ref) for leaky and
  all-or-nothing vaccines).
- `coverage`: probability that a traced contact is actually vaccinated
  (consent, absence, exclusion criteria, logistics). Default 1. A number, a
  distribution or a function `(rng, contact) -> ...`, for example age
  dependent, or reading [`vaccine_acceptance`](@ref) to cluster refusal by
  group.
- `delay_to_immunity`: days from vaccination to immunity. Default 0, as for
  PEP; set it for a vaccine that takes time to protect.
- `post_exposure_efficacy`: probability that the dose stops an infection the
  contact already has (default 0). Needs `incubation_period` from
  [`clinical_presentation`](@ref).
- `disease_efficacy`: the reduction, given infection, in the probability that the
  vaccinated contact reaches each named state of the progression, such as
  `(symptomatic = 0.5, died = 0.9)` (default none). See "Disease" in
  [`AbstractVaccination`](@ref).
- `eligibility_window`: days after exposure beyond which a contact is no longer
  vaccinated (default `Inf`), as in filovirus protocols where vaccination
  more than about 21 days after exposure is pointless. A number or a function
  `(rng, contact) -> ...`.
- `dose_delay`, `requires_dose`: for second and later doses (below).
- `leaky_waning`, `all_or_nothing_duration`, `dose_label`: see
  [`AbstractVaccination`](@ref).
- `effect`: an [`AbstractVaccineEffect`](@ref) of your own, in place of the effect
  keywords above.

`delay_to_immunity`, `infectiousness_efficacy`, `post_exposure_efficacy` and each entry of
`disease_efficacy` take the same forms as `leaky_efficacy` (a number, a
distribution or a function `(rng, ind) -> ...`), drawn once per contact when
the dose is given. `dose_delay` is drawn when the dose is scheduled. A dose
that moves to an earlier trace draws `dose_delay` and `delay_to_immunity` again.

The window is checked on the day of vaccination, so a contact vaccinated just
inside it with a long `delay_to_immunity` is still vaccinated, and whether
immunity comes in time is then decided at each exposure. On a network or
household model, a contact not yet infected when the dose is due is
vaccinated as though the window were open, since their own exposure is not
yet known; once the race settles their infection, the dose is withdrawn if
the window turns out not to cover it, counting against no capacity from then
on.

!!! warning "The window is measured to *this* dose, `dose_delay` included"
    A second dose is given `dose_delay` days after the trace, and the window
    is checked against that day. Copying a first dose's
    `eligibility_window` onto a booster therefore rejects almost every
    booster, since `dose_delay` alone usually exceeds the window. Leave a
    later dose at the default `Inf` unless the protocol has a deadline on
    that dose itself.

# Post-exposure and infectiousness effects

`post_exposure_efficacy` can stop an infection when immunity (vaccination
plus `delay_to_immunity`) arrives after the exposure but before the contact's
symptom onset. A stopped infection transmits as usual until immunity arrives
and not at all afterwards. It never has symptoms, so nothing triggered by
onset happens (isolation, tracing, onset-timed transitions), and no
transition in the `progression` takes effect at or after that time, so there
is no later hospitalisation, death or other outcome; transitions before it
stand. A stopped infection is still a case: it is counted by
[`chain_statistics`](@ref) and listed by [`linelist`](@ref) with no onset date
and a `date_infection_aborted` column. Where immunity is already in place at
the exposure, the dose instead prevents the infection with the same
probability. That is all it does for a contact who never has symptoms, so such
a contact exposed before immunity is not protected. `post_exposure_efficacy`
therefore already covers every exposure `leaky_efficacy` would; set one or the
other, since setting both counts the protection twice.

`infectiousness_efficacy` leaves the contact's infection and illness in place but
prevents each of their transmissions after immunity with this probability,
whenever their onset is. It therefore also reduces onward cases from contacts
already infected when vaccinated. `post_exposure_efficacy` and
`infectiousness_efficacy` act independently, giving a vaccine that stops some
infections and reduces the infectiousness of the rest. Setting `leaky_efficacy` and
`infectiousness_efficacy` to the same value gives a vaccine that acts equally on
susceptibility and infectiousness.

!!! warning "`leaky_efficacy` changes nothing when contacts are traced after their infector is isolated"
    By default `ContactTracing` reaches a contact once its infector has
    been isolated, and perfect `Isolation` already prevents every later
    transmission to that contact. A dose acting only through `leaky_efficacy`
    then leaves results unchanged, with or without quarantine
    (`action = FlagOnly()`). `leaky_efficacy` has infections to prevent
    only when a contact can still be infected after being traced: with
    leaky isolation (`post_isolation_transmission > 0`), when tracing
    starts before isolation (for example `eligibility = OnSymptomOnset()`),
    or in a `depth > 1` ring through people who keep transmitting after
    being traced. `infectiousness_efficacy` acts on the contact's own later
    transmission, which quarantine already prevents, so it matters when
    tracing does not quarantine; `post_exposure_efficacy` acts on the
    infection the contact already has. Under quarantine,
    `post_exposure_efficacy` can lower containment, because a stopped
    infection never has symptoms and so no longer triggers tracing of the
    people it infected before the dose.

# Disease

`disease_efficacy` does not change transmission. It lowers the probability that
a transition of the `progression` into a named state happens, for a case that is
immune when the transition starts, for example a lower case fatality ratio among
vaccinated cases:

```julia
RingVaccination(leaky_efficacy = 0.6, disease_efficacy = (admitted = 0.5, died = 0.7))
```

The case's `Hospitalisation` and `Death` read nothing of the vaccine: their
`probability` is multiplied by `1 - 0.5` and `1 - 0.7`. See "Disease" in
[`AbstractVaccination`](@ref).

`leaky_waning` does not apply to `disease_efficacy`, so with `leaky_waning` set,
protection against infection fades while protection against disease stays. To
make it fade too, give the transition a `probability` that applies the decay
itself, from immunity to the transition's start, and leave the state out of
`disease_efficacy`.

# Second and later doses

A dose is given at the trace, or `dose_delay` days after it.
`requires_dose` names a dose the contact must have received by the time this
dose is due; a contact without it does not get this dose. It can also be a
rule of your own, read by [`has_required_dose`](@ref EpiBranch.has_required_dose). A prime-boost
schedule is two `RingVaccination`s:

```julia
[
    RingVaccination(leaky_efficacy = 0.6, delay_to_immunity = 21.0,
        coverage = 0.8, dose_label = :prime),
    RingVaccination(leaky_efficacy = 0.5, dose_delay = Uniform(28.0, 42.0),
        delay_to_immunity = 14.0, coverage = 0.9,
        requires_dose = :prime, dose_label = :boost),
]
```

The boost is given on average five weeks after the trace to 90% of those
primed (the other 10% lost to follow-up) and protects 14 days later. Doses
act independently, so reaching 80% protection in total from a 60% prime
needs `leaky_efficacy = 0.5` on the boost (`(0.8 - 0.6) / (1 - 0.6)`), the
protection it adds among those the prime left unprotected.

List a dose after the dose it requires: interventions are applied in order,
so a boost listed first would find no prime and never be given. The required
dose may come from any vaccination, such as a [`MassVaccination`](@ref)
prime; a contact whose prime falls after the boost is due is not boosted.
Between two ring doses, a boost `dose_delay` shorter than the prime's is
rejected when the [`ModelSpec`](@ref) is built, since the boost could never
be given. A `dose_delay` drawn from a distribution is rejected when even its
longest delay falls before the prime's shortest, and gives a warning when the
two ranges overlap, because contacts whose draws come out in the wrong order
go without the boost. A function, or a distribution without a known range,
cannot be checked in advance; a dose whose draw falls before the required dose
is then skipped for that contact.

A dose is recorded when it is due, whether or not the contact was infected
in the meantime, so counts of later doses are counts of doses scheduled.

In network and household models, infectors settle in order of infection, not
of isolation, so a contact can be traced late from one infector and later
traced earlier still from a second infector whose own isolation came first. A
contact has their dose moved to the earliest trace found rather than
staying at the first, and a contact settled before any dose gets one from a
later trace. A dose given to a settled contact leaves their
infection, onset and onward transmission unchanged. A dose another vaccination already
gave keeps its date.

A person traced only after their own infection has settled is given a dose, but
the dose does not change their infection, onset or onward transmission.
`post_exposure_efficacy` and `infectiousness_efficacy` therefore understate the
effect of the dose for them. On a random network of 300 nodes with a mean of six
contacts, `ContactTracing` (`depth = 2`) from symptom onset and both efficacies
0.8, such people were 2% of cases with 90% of contacts traced and 11% with 50%
traced (measured before these contacts were given a dose). At
most 3% of cases were infected by these people after a dose could have taken
effect. The final size is therefore overstated by at most that share times
`infectiousness_efficacy`.

`leaky_waning` scales `leaky_efficacy`, `infectiousness_efficacy` and `post_exposure_efficacy` by
the time since this contact became immune. Post-exposure protection acts the
moment immunity arrives and uses `leaky_waning(0)`, so a `leaky_waning` that builds up
first, such as `dt -> min(1, dt / 14)`, stops no infections.

For extension authors: each contact's dose is recorded in `ind.state` under
`:vaccinated`, `:vaccination_time`, `:vaccine_draw`, `:immunity_time` and
`:disease_efficacy` (with the `dose_label` as a suffix for a non-default
label), plus `:post_exposure_efficacy` when it varies between people.
"""
struct RingVaccination{V <: AbstractVaccineEffect, C, DD, R, W, PE} <: AbstractVaccination
    effect::V
    coverage::C
    dose_delay::DD
    requires_dose::R
    eligibility_window::W
    post_exposure_efficacy::PE
end

function RingVaccination(;
        coverage = 1.0, dose_delay = 0.0, requires_dose = nothing,
        eligibility_window = Inf, post_exposure_efficacy = 0.0,
        effect = nothing, keywords...
    )
    _check_effect_keywords(
        RingVaccination,
        (
            :coverage, :dose_delay, :requires_dose, :eligibility_window,
            :post_exposure_efficacy,
        ), keywords
    )
    _check_probability(coverage, "coverage")
    _check_not_nan(dose_delay, "dose_delay")
    return RingVaccination(
        _effect_from(RingVaccination, effect, keywords), coverage, dose_delay,
        requires_dose, eligibility_window, post_exposure_efficacy
    )
end

vaccine_effect(rv::RingVaccination) = getfield(rv, :effect)

function required_fields(rv::RingVaccination)
    return _maybe_positive(rv.post_exposure_efficacy) ? [:traced, :incubation_period] : [:traced]
end
required_dose(rv::RingVaccination) = rv.requires_dose

# Full-strength post-exposure efficacy of dose `rv` for `ind`: the scalar off
# the intervention, or the draw stored when the dose was given. A contact with
# no dose of this vaccination has no draw stored and reads zero, and so does a
# person the dose does not protect.
function _post_exposure_efficacy(rv::RingVaccination, ind)
    return dose_value(
        rv.post_exposure_efficacy, _post_exposure_efficacy_key,
        dose_label(rv), ind
    )
end

function record_effect_draws!(rv::RingVaccination, contact, label, rng)
    store_draw!(
        rv.post_exposure_efficacy, _post_exposure_efficacy_key, label, contact,
        rng
    )
    return nothing
end

# Contact-side risk. `leaky_efficacy` blocks an exposure that comes after immunity,
# and so does `post_exposure_efficacy`: a dose whose immunity is already in
# place when the contact is exposed prevents the infection outright, the limit
# of aborting it the moment it starts. This is also all a dose can do for a
# contact with no onset to race (asymptomatic). Both act at the same immunity
# time, so they combine into one block, drawn once, and `leaky_waning` scales
# both by the same fraction.
function _contact_risk(rv::RingVaccination, contact)
    post = _post_exposure_efficacy(rv, contact)
    post > 0.0 || return _susceptibility_risk(rv, contact)
    effect = vaccine_effect(rv)
    label = dose_label(effect)
    vacc_t = _dose_time(label, contact)
    vacc_t === nothing && return nothing
    draw = _dose_draw(effect, contact, label)
    imm_t = _immunity_time(rv, contact, vacc_t)
    waning = leaky_waning(rv)
    static = _static_block(effect, draw)
    if static !== nothing && waning === nothing
        return Risk(event_time = imm_t, block_probability = 1 - (1 - static) * (1 - post))
    end
    return Risk(
        event_time = imm_t,
        block_probability = (rng, parent, c, state) -> begin
            leaky = draw === nothing ? 0.0 :
                blocked_probability(effect, draw, c.infection_time - vacc_t)
            retained = _retained(waning, c.infection_time - imm_t)
            1 - (1 - leaky) * (1 - post * retained)
        end
    )
end

# The block a dose gives at every exposure after its immunity, when that does not
# change over time: a number, or `nothing` where it does (waning, or protection
# that ends). A person with no draw has no such protection.
_static_block(effect, ::Nothing) = 0.0
function _static_block(effect::VaccineEffect, draw::VaccineDraw)
    effect.leaky_waning === nothing && _never_ends(draw.duration) || return nothing
    return draw.protected * draw.leaky
end
_static_block(effect, draw) = nothing

# A dose given after the exposure can still abort the infection, so long as
# immunity arrives before symptom onset. The contact then stays infected up to
# its immunity time and transmits as usual until then; after it, it transmits
# nothing (the engine's `AbortedInfection` risk source). It has no onset, and
# `resolve_transitions!` ends its clinical course at the abort time.
#
# The draw happens in the intervention phase, when the dose is recorded and
# again each time a contact already given the dose is exposed. It cannot happen
# later, because a contact's onset and clinical course are resolved together
# with its infection. The draw is made only when immunity falls between the
# exposure and onset, so a dose that cannot abort anything leaves the random
# stream untouched. The exposure is the contact's provisional infection time,
# its earliest exposure when several infectors reach it. If that exposure turns
# out not to be the infection, the engine discards the abort (see
# `abort_infection!`), and a contact that escaped it gets a fresh draw at its
# next exposure. `action_draw!` caches the draw against this exposure, so a
# continuous-time race, which settles a contact's infection before checking a
# dose already recorded against it and can then reconsider the same contact at
# the same exposure through its usual candidate discovery, does not draw twice
# for one exposure.
#
# Callers check `_maybe_positive(rv.post_exposure_efficacy)` first: the
# vaccination time comes untyped from the contact's state, so an
# unconditional call would dispatch dynamically for every vaccinated
# contact of a dose that cannot abort.
function _abort_infection!(rv::RingVaccination, contact, vacc_t, rng)
    incubation = _state_real(contact.state, :incubation_period, NaN)
    isnan(incubation) && return nothing
    is_asymptomatic(contact) && return nothing
    post = _post_exposure_efficacy(rv, contact)
    post > 0.0 || return nothing
    immunity = _immunity_time(rv, contact, vacc_t)
    exposure = contact.infection_time
    exposure < immunity < exposure + incubation || return nothing
    # The abort acts the moment immunity arrives and takes the protection the
    # dose retains then: the block `_contact_risk` applies to an exposure
    # coinciding with immunity.
    post *= _retained(leaky_waning(rv), 0.0)
    # Waning can take the retained protection to zero, and a dose that cannot
    # abort anything must not draw: the draw would never succeed and would still
    # move every later draw in the run.
    post > 0.0 || return nothing
    covered = action_draw!(contact, _action_key(rv, :abort, exposure)) do
        _covers(post, contact, rng)
    end
    covered || return nothing
    abort_infection!(contact, immunity)
    return nothing
end

# Undoes exactly what `_record_vaccination!` and `record_effect_draws!` wrote,
# leaving `ind` reading as never given this dose: `_dose_time`,
# `vaccine_efficacy`, `immunity_time`, `disease_efficacy` and the per-dose
# post-exposure efficacy all fall back to their unvaccinated defaults.
# `CapacityConstrained` keeps a running count of `_vaccinated_key` uses rather
# than rescanning for it on every call, so clearing it here only
# becomes the refund once that count is updated: its own cache's
# `_drop_withdrawn!` finds the flag gone the next time it is consulted, and
# the dose it had counted becomes available to another candidate again.
function _withdraw_dose!(rv::RingVaccination, ind)
    label = dose_label(rv)
    ind.state[_vaccinated_key(label)] = false
    ind.state[_vaccination_time_key(label)] = Inf
    delete!(ind.state, _vaccine_efficacy_key(label))
    delete!(ind.state, _vaccine_draw_key(label))
    delete!(ind.state, _immunity_time_key(label))
    delete!(ind.state, _disease_efficacy_key(label))
    _refresh_disease_protection!(ind)
    delete!(ind.state, _symptom_protection_key(label))
    _refresh_symptom_protection!(ind)
    delete!(ind.state, _post_exposure_efficacy_key(label))
    return nothing
end

# A dose given to a pending, still-uninfected member of the race is recorded
# on it before its own infection is settled, with the window assumed open
# and, for `_abort_infection!`, nothing yet to check against
# (`contact.infection_time` is still `NaN`, so it does not draw). Once the
# race settles that member's infection, this reconsiders both against the
# now-final exposure: a dose the window turns out not to cover is withdrawn
# outright, and one it does cover has its post-exposure protection
# reconsidered, which suppresses onset and the clinical transitions as a dose
# given after the exposure does.
#
# The protection derives from the recorded dose rather than from a schedule's
# clock, as `persistent_competing_risks` says, so a `Scheduled` wrapper that
# has since switched off does not withdraw it.
function on_infection_settled!(rv::RingVaccination, ind, state, rng)
    vacc_t = _dose_time(dose_label(rv), ind)
    vacc_t === nothing && return nothing
    window = action_draw!(ind, _action_key(rv, :eligibility_window)) do
        _sample_time(rv.eligibility_window, rng, ind)
    end
    if !_within_window(window, ind, vacc_t)
        _withdraw_dose!(rv, ind)
        return nothing
    end
    _maybe_positive(rv.post_exposure_efficacy) || return nothing
    _abort_infection!(rv, ind, vacc_t, rng)
    return nothing
end

# Combine the contact-side risk with the onward-infectiousness risk (acting on
# the parent). The engine's `_iter_risks` helper accepts a tuple of risks. The end of an aborted infection is not among them: the engine's
# `AbortedInfection` risk source applies it for as long as the abort is
# recorded, so it stays in force when a `Scheduled` wrapper switches this
# intervention off.
function competing_risk(rv::RingVaccination, parent, contact, state)
    return _combine_risks(_contact_risk(rv, contact), _onward_risk(rv, parent, contact))
end

# A contact with no exposure yet (a `NaN` infection time) has not exceeded any
# window, so a pre-exposure dose is always within it.
function _within_window(w, ind, vacc_t)
    return isnan(ind.infection_time) || vacc_t - ind.infection_time <= w
end

_covers(p::Real, ind, rng) = p >= 1.0 || _draw_below(rng, p)
_covers(p, ind, rng) = _draw_below(rng, sample_value(p, rng, ind))

# A dose that requires an earlier one is given only to contacts who
# received it by the time this dose falls due, so `coverage` on the later
# dose is the retention among those who had the earlier one. The check
# reads the required dose's stored time, because a vaccination such as
# `MassVaccination` records a dose as soon as it draws a time, and that
# time can fall after the later dose.
function _has_required_dose(v::AbstractVaccination, ind, vacc_t)
    return has_required_dose(required_dose(v), ind, vacc_t)
end

"""
    _validate_dose_schedule(interventions)

Check that every vaccination requiring an earlier dose is listed after the
dose it requires, and, when both are ring doses, is not scheduled to arrive
before it. The stack is applied in order, so a dose placed before the one it
requires would silently never be given. Two ring doses are timed from the
same trace, so a shorter `dose_delay` on the later dose would likewise mean
it is never given. Other schedules, and delays whose bounds cannot be read,
are checked per contact when the dose falls due.
"""
function _validate_dose_schedule(interventions)
    # Each delay is held as it was given, so a `dose_delay` carrying a
    # derivative passes through the schedule unconverted.
    given = Dict{Symbol, Any}()
    for iv in interventions
        vacc = _innermost(iv)
        vacc isa AbstractVaccination || continue
        label = dose_label(vacc)
        offset = _dose_offset(vacc)
        for req in required_dose_labels(required_dose(vacc))
            haskey(given, req) || throw(
                ArgumentError(
                    "vaccination with dose_label = :$label requires dose :$req, " *
                        "which is not given earlier in the intervention stack. " *
                        "List a dose after the dose it requires."
                )
            )
            _check_dose_order(label, req, offset, given[req])
        end
        given[label] = offset
        _warn_double_counted_efficacy(vacc)
    end
    return nothing
end

# Both ring doses are timed from the same trace, so their `dose_delay`s decide
# whether the later dose can be given at all. A delay drawn from a distribution
# is judged on its support: a dose whose latest possible delay still falls before
# the earliest possible delay of the dose it requires could never be given, and
# is rejected as a scalar one would be. Supports that merely overlap boost some
# contacts and skip the rest, which is worth a warning since the reason for the
# missing doses is otherwise invisible.
function _check_dose_order(label, req, offset, req_offset)
    bounds = _delay_bounds(offset)
    req_bounds = _delay_bounds(req_offset)
    (bounds === nothing || req_bounds === nothing) && return nothing
    lo, hi = bounds
    req_lo, req_hi = req_bounds
    hi < req_lo && throw(
        ArgumentError(
            "vaccination with dose_label = :$label requires dose :$req but is " *
                "scheduled earlier than it (a dose_delay of at most $hi days after the " *
                "trace, against at least $req_lo for dose :$req). A dose cannot be " *
                "given before the dose it requires."
        )
    )
    lo < req_hi && @warn "This dose's dose_delay $(_reaches_below(lo)), so it can " *
        "fall before dose :$req, which it requires and whose own dose_delay " *
        "$(_reaches_above(req_hi)). Contacts whose draws come out in that " *
        "order go without this dose." dose_label = label
    return nothing
end

# An unbounded support has no number worth quoting, so the warning describes it
# in words instead.
function _reaches_below(lo)
    return isfinite(lo) ? "reaches $lo days after the trace" : "has no lower bound"
end
_reaches_above(hi) = isfinite(hi) ? "can reach $hi days" : "has no upper bound"

"""Bounds `(lo, hi)` on a dose delay, or `nothing` where they cannot be read: a
dose not timed from the trace, a delay given as a function, or a distribution
that does not report its support."""
_delay_bounds(x::Real) = (x, x)
function _delay_bounds(d::Distribution)
    lo = _support_bound(minimum, d)
    hi = _support_bound(maximum, d)
    return (lo === nothing || hi === nothing) ? nothing : (lo, hi)
end
_delay_bounds(_) = nothing

# `minimum` and `maximum` are an optional part of the `Distribution` interface:
# a distribution defining neither falls through to `Base.minimum`, which
# tries to iterate it and throws a `MethodError`. Such a bound comes back as
# `nothing` and the caller makes the cautious assumption. Any other error is
# the distribution failing for its own reasons and is rethrown.
function _support_bound(f, d)
    bound = try
        f(d)
    catch err
        err isa MethodError || rethrow()
        return nothing
    end
    return bound isa Real ? bound : nothing
end

# Immunity before onset is a weaker condition than immunity before exposure, so
# a dose setting both fields blocks with `1 - (1 - e1)(1 - e2)` for any contact
# vaccinated before its exposure. That is common once isolation is leaky,
# because a contact's trace time comes from its infector's course and not from
# its own. Only the scalar forms can be checked; a function or distribution
# protection or post_exposure_efficacy is left alone.
_warn_double_counted_efficacy(::AbstractVaccination) = nothing
function _warn_double_counted_efficacy(rv::RingVaccination)
    rv.post_exposure_efficacy isa Real && rv.post_exposure_efficacy > 0.0 || return nothing
    leaky_efficacy(rv) isa Real && leaky_efficacy(rv) > 0.0 || return nothing
    @warn "RingVaccination sets both `leaky_efficacy` and `post_exposure_efficacy`, " *
        "which compose as independent risks and so over-protect any contact " *
        "vaccinated before its exposure. `post_exposure_efficacy` already " *
        "covers those contacts; set one or the other." dose_label = dose_label(rv) maxlog = 1
    return nothing
end

"""Days from the trace to this dose, as the `dose_delay` was given, or `nothing`
for a vaccination not timed from the trace. [`RingVaccination`](@ref) is the only
one timed from it."""
_dose_offset(::AbstractVaccination) = nothing
_dose_offset(rv::RingVaccination) = rv.dose_delay

# ── GroupVaccination ─────────────────────────────────────────────────

"""
    GroupVaccination(; leaky_efficacy, infectiousness_efficacy = 0.0,
                     all_or_nothing_efficacy = 1, eligibility = OnLabConfirmation(),
                     coverage = 1.0, dose_delay = 0.0, group_key = :group,
                     disease_efficacy = (;), delay_to_immunity = 0.0,
                     leaky_waning = nothing, all_or_nothing_duration = Inf,
                     dose_label = :default, effect = nothing)

Vaccinate everyone in a case's group (a community, health area or household)
once a case there is confirmed or suspected: the usual fallback when no ring
of contacts can be traced. Every member is vaccinated, whether or not they
have any traced link to the case. Groups come from the [`groups`](@ref)
population characteristic (stored under `group_key`, default `:group`).

# Examples
```julia
# Vaccinate the whole community 2 days after a case there is lab-confirmed
GroupVaccination(leaky_efficacy = 0.7, eligibility = OnLabConfirmation(), dose_delay = 2.0)
```

# Arguments
- `eligibility`: which cases trigger vaccination of their group, using the
  same rules as [`ContactTracing`](@ref) but applied to the case:
  `OnLabConfirmation()` (default) once a case has tested positive,
  `OnSymptomOnset()` on suspicion alone, combined with `&`, `|` and `!`. The
  rule's [`trigger_time`](@ref EpiBranch.trigger_time) sets when the group
  counts as having a case.
- `dose_delay`: days from that trigger to vaccination, for example the time a
  vaccination team needs to reach the group. A number, a distribution or a
  function, drawn once per member, so members can be reached on different
  days. If the dose moves to an earlier trigger, `dose_delay` and
  `delay_to_immunity` are drawn again.
- `coverage`, `leaky_efficacy`, `infectiousness_efficacy`, `all_or_nothing_efficacy`,
  `disease_efficacy`, `delay_to_immunity`, `leaky_waning`, `all_or_nothing_duration`, `dose_label`,
  `effect`: as for [`RingVaccination`](@ref). Pairing `coverage`
  with [`vaccine_acceptance`](@ref) on the same `group_key` clusters refusal by
  group. `disease_efficacy` does not wane.

A group is vaccinated at the trigger time of its *earliest* eligible case;
later cases in the same group do not move the date. Members who appear later
(a case infected later in the same group) are vaccinated at that same date
plus `dose_delay`, so they are protected only from exposures after that, as
for members already present. Doses grow with group size, where
[`RingVaccination`](@ref) doses grow with ring size.

# Group vaccination as a fallback to ring vaccination

Listing a [`RingVaccination`](@ref) before a `GroupVaccination` with the
same `dose_label` makes the group dose a fallback: a member the ring has
already vaccinated is skipped, so the group dose reaches only those the ring
did not:

```julia
[ContactTracing(OnLabConfirmation(), 0.7, Exponential(1.0), Quarantine(duration = 7.0)),
 RingVaccination(leaky_efficacy = 0.9),
 GroupVaccination(leaky_efficacy = 0.6)]
```

Needs the group characteristic and whatever `eligibility` needs, such as the
test result from [`Isolation`](@ref) for the default `OnLabConfirmation()`.

Unlike [`RingVaccination`](@ref) and [`MassVaccination`](@ref), which act
only on new contacts as they are made, `GroupVaccination` also checks a case's
group once its own infection is settled, on every model: an index case, or
one whose own trigger (such as lab confirmation) only becomes true after it
last made a contact, is still reached.

In network and household models, the dose can also reach the settling case
itself and members not yet infected, subject to scheduling and capacity.
Cases there are settled in order of infection, not of eligibility, so a
member can turn out eligible earlier than the person who infected them. A
member whose infection is not yet settled has their dose moved earlier if an
earlier trigger is found later; a member already settled keeps their dose
date, as does a dose another vaccination already gave.

For a campaign with repeat visits, `coverage` is the final probability of being
reached, and `dose_delay` can describe the first successful visit. A person
not covered is not marked as having refused: record willingness as a
population characteristic when that distinction matters. See
[Repeat campaign visits](@ref) for an example using these inputs.
"""
struct GroupVaccination{V <: AbstractVaccineEffect, E <: TraceEligibility, C, DD} <:
    AbstractVaccination
    effect::V
    eligibility::E
    coverage::C
    dose_delay::DD
    group_key::Symbol
end

function GroupVaccination(;
        eligibility = OnLabConfirmation(), coverage = 1.0,
        dose_delay = 0.0, group_key = :group, effect = nothing, keywords...
    )
    _check_effect_keywords(
        GroupVaccination,
        (:eligibility, :coverage, :dose_delay, :group_key), keywords
    )
    return GroupVaccination(
        _effect_from(GroupVaccination, effect, keywords), eligibility, coverage,
        dose_delay, group_key
    )
end

vaccine_effect(gv::GroupVaccination) = getfield(gv, :effect)

function required_fields(gv::GroupVaccination)
    return union([gv.group_key], required_fields(gv.eligibility))
end

# A group's members under `key`, from an index this intervention keeps in the
# run's `scratch` and grows incrementally as `state.individuals` grows: only
# the tail added since the last query is scanned, rather than every individual
# on every call. Correct because membership is set once, at creation, and never
# changes afterwards (see `groups`/`group_attribute`), so an id already indexed
# never needs revisiting. On a lazily populated model (see
# `EpiBranch.lazily_populate!`), `state.individuals` is already at its full
# length from the start, so the first call realises everyone not yet created:
# knowing who belongs to a group needs the whole population, the same as
# `acts_on_population` does.
function _group_members(state::SimulationState, key::Symbol, group)
    seen, index = get!(state.scratch, (:group_members, key)) do
        (Ref(0), Dict{Any, Vector{Int}}())
    end::Tuple{Base.RefValue{Int}, Dict{Any, Vector{Int}}}
    n = length(individuals(state))
    for id in (seen[] + 1):n
        g = get(_realised!(state, id).state, key, nothing)
        g === nothing && continue
        push!(get!(index, g, Int[]), id)
    end
    seen[] = n
    return get(index, group, Int[])
end

# What `GroupVaccination` remembers of each group between calls, kept in the
# run's `scratch` so that a call costs time in the members not yet dealt with
# and not in the size of the group. It holds the trigger time of the group so
# far and a queue of the members still to be offered a dose at that trigger.
# Only a case settling can bring a trigger forward, so each call folds in just
# the members it is handed. A member leaves the queue once it has nothing left
# to be offered. A trigger that moves earlier puts the whole group back in the
# queue, because a dose already given may then move (see `may_revise`).
mutable struct _GroupOffers
    gv::Any
    trigger::Dict{Any, Float64}
    queue::Dict{Any, Vector{Int}}
    seen::Dict{Any, Int}
end

# The intervention is model data, so a copied run keeps the same object. The
# record is matched to its intervention by identity, and a deep-copied one
# holding a vector (a `DiscreteNonParametric` delay, say) is not identical to
# the model's, which would drop every group's trigger and queue.
function Base.deepcopy_internal(rec::_GroupOffers, seen::IdDict)
    haskey(seen, rec) && return seen[rec]::_GroupOffers
    copied = _GroupOffers(
        rec.gv, Base.deepcopy_internal(rec.trigger, seen),
        Base.deepcopy_internal(rec.queue, seen), Base.deepcopy_internal(rec.seen, seen)
    )
    seen[rec] = copied
    return copied
end

function _group_offers(gv::GroupVaccination, state)
    key = (:group_offers, gv.group_key, dose_label(gv))
    rec = get(state.scratch, key, nothing)
    if rec === nothing || !(rec.gv === gv)
        rec = _GroupOffers(
            gv, Dict{Any, Float64}(), Dict{Any, Vector{Int}}(), Dict{Any, Int}()
        )
        state.scratch[key] = rec
    end
    return rec::_GroupOffers
end

# Fold `m`, a member of `group`, into the group's trigger time: the earliest
# time any of its cases meets `eligibility`, tested against the case itself in
# both the infector and contact slots since the policy describes a property of
# a case, not a pair. A trigger that moves earlier puts every member of the
# group back in the queue.
function _note_trigger!(rec::_GroupOffers, gv::GroupVaccination, state, m, group)
    is_infected(m) || return nothing
    is_eligible(gv.eligibility, m, m, state) || return nothing
    tt = trigger_time(gv.eligibility, m, state)
    isnan(tt) && return nothing
    tt < get(rec.trigger, group, Inf) || return nothing
    rec.trigger[group] = tt
    empty!(get!(rec.queue, group, Int[]))
    rec.seen[group] = 0
    return nothing
end

# The queue of the group, with any members gained since the last call added.
function _queued_members(rec::_GroupOffers, gv::GroupVaccination, state, group)
    ids = _group_members(state, gv.group_key, group)
    queue = get!(rec.queue, group, Int[])
    seen = get(rec.seen, group, 0)
    for i in (seen + 1):length(ids)
        push!(queue, ids[i])
    end
    rec.seen[group] = length(ids)
    return queue
end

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
The number protected comes from one binomial draw, whose cost is independent of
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
# closed form below: `coverage * all_or_nothing_efficacy * leaky_efficacy`, since a secondary case is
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
