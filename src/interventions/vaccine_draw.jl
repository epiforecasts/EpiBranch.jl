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
