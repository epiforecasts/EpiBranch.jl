# ── Susceptibility and infectiousness as default risk sources ────────
#
# The host's susceptibility and the infector's infectiousness are not
# special engine rules. They are default risk sources on the same
# [`competing_risk`](@ref) surface interventions use: the engine composes
# them with the user's interventions and privileges neither, and a user
# could replace or extend them the same way.

"""Partial susceptibility of the exposed person: a contact whose
`susceptibility` is below 1 escapes infection with probability
`1 - susceptibility`. Applied to every exposure in a branching process, like
an intervention's [`competing_risk`](@ref)."""
struct HostSusceptibility end
function competing_risk(::HostSusceptibility, parent, contact, state)
    return contact.susceptibility < 1.0 ?
        Risk(block_probability = 1.0 - contact.susceptibility) : nothing
end

"""Reduced infectiousness of the infector: a case whose `infectiousness` is
below 1 fails to infect each contact with probability `1 - infectiousness`.
Applied to every exposure in a branching process, like an intervention's
[`competing_risk`](@ref)."""
struct InfectorInfectiousness end
function competing_risk(::InfectorInfectiousness, parent, contact, state)
    return parent.infectiousness < 1.0 ?
        Risk(block_probability = 1.0 - parent.infectiousness) : nothing
end

"""Only infected people transmit. A contact who was not infected can still
be followed up for its own contacts (for example to trace contacts of
contacts, see [`keep_active`](@ref)), but none of those contacts is infected
through them. Has no effect when everyone being followed is infected."""
struct InfectiousSource end
function competing_risk(::InfectiousSource, parent, contact, state)
    return is_infected(parent) ? nothing : Risk(block_probability = 1.0)
end

"""Immunity after infection: a person who has been infected cannot be
infected again until [`susceptible_again_time`](@ref), which is `Inf` (never)
unless a natural-history step sets it. Every model over a fixed population,
built in or written against [`contacts_of`](@ref), applies it to every settled
member once its `progression` can reach `:susceptible_again`, with no change
needed to how it names contacts. A model allows reinfection by adding a step
to its `progression` that sets `:susceptible_again_time` and declares
`:susceptible_again` through [`produced_states`](@ref). A step that sets the
time without declaring the state is ignored. When the person is reinfected, the
earlier infection is kept as a past episode (see [`close_episode!`](@ref))."""
struct HostImmunity end
function competing_risk(::HostImmunity, parent, contact, state)
    is_infected(contact) || return nothing
    return Risk(block_probability = 1.0, release_time = susceptible_again_time(contact))
end

"""End of a transmission route's window: no infection happens at or after
the earliest of the route's `until` events for the infector (death, recovery,
burial and so on), because the infector stopped transmitting by that route
before the contact would have happened. Routes without `until` (the default)
are not affected."""
struct WindowCensor end
function competing_risk(::WindowCensor, parent, contact, state)
    until = get(contact.state, :censor_until, nothing)
    until === nothing && return nothing
    t_end = _close_at(parent, (Symbol(s, :_time) for s in until))
    isfinite(t_end) || return nothing
    return Risk(event_time = t_end, block_probability = 1.0)
end

"""Stopped infections: a case whose infection was stopped before symptom
onset ([`abort_infection!`](@ref EpiBranch.abort_infection!), as post-exposure
vaccination with [`RingVaccination`](@ref) does) infects nobody from that
time on, whether or not the intervention that stopped it is still active."""
struct AbortedInfection end
function competing_risk(::AbortedInfection, parent, contact, state)
    _infection_aborted(parent) || return nothing
    return Risk(event_time = infection_aborted_time(parent), block_probability = 1.0)
end

# The built-in risk sources, in the order they apply. The calls are written out
# because a loop over a tuple of more than four distinct types is not
# union-split and would dispatch dynamically on every edge, for every model.
function _builtin_risk_blocks(parent, contact, state, transmission_time)
    _risk_blocks(InfectiousSource(), parent, contact, state, transmission_time) &&
        return true
    _risk_blocks(HostImmunity(), parent, contact, state, transmission_time) &&
        return true
    _risk_blocks(WindowCensor(), parent, contact, state, transmission_time) &&
        return true
    _risk_blocks(AbortedInfection(), parent, contact, state, transmission_time) &&
        return true
    _risk_blocks(HostSusceptibility(), parent, contact, state, transmission_time) &&
        return true
    _risk_blocks(InfectorInfectiousness(), parent, contact, state, transmission_time) &&
        return true
    return false
end

# The built-in sources the models over a fixed population compose, where each
# pair draws its contact times from a kernel. Only two of the six apply there.
# Two can never apply: an infector has settled and so is infected by
# construction, and route censoring is the infectious window's job rather than
# a tag written on a contact. The other two, the per-individual
# susceptibility and infectiousness, are rate multipliers on those models
# rather than per-contact blocks: each one scales the hazard a pair meets at
# (`_traits_scaled_draw`) or the pressure a susceptible absorbs, so resolving
# them here again would count them twice. `HostImmunity` does apply: a
# candidate the race proposes can be a settled member offered again once the
# race allows reinfection (see `_allows_reinfection` in race_closing.jl), and this
# is where that candidate is held back until `susceptible_again_time`.
function _sellke_builtin_risk_blocks(parent, contact, state, transmission_time)
    _risk_blocks(HostImmunity(), parent, contact, state, transmission_time) &&
        return true
    return _risk_blocks(AbortedInfection(), parent, contact, state, transmission_time)
end

"""Apply one risk source's [`competing_risk`](@ref)(s) to a transmission;
return `true` if any active risk blocks it. Built-in risk sources and
interventions share this single risk-evaluation path."""
function _risk_blocks(source, parent, contact, state, transmission_time)
    risks = _iter_risks(competing_risk(source, parent, contact, state))
    return _risks_block(risks, parent, contact, state, transmission_time)
end

# Where a risk's time or probability is drawn from. A number draws nothing
# and takes no stream of its own.
_risk_stream(::Real, rng, pair, purpose) = rng
_risk_stream(value, rng, pair, purpose) = stream(rng, pair, purpose)

# A call per kind of answer `competing_risk` gives, so a source that answers
# with one of a few types has each loop compiled for its own type. Because the
# purpose of a stream does not name the source, two scenarios that differ in the
# type of a source, or in a wrapper around it, draw the same values for a pair.
function _risks_block(risks, parent, contact, state, transmission_time)
    rng = state.rng
    pair = (parent.id, contact.id)
    for (i, risk) in enumerate(risks)
        event_rng = _risk_stream(risk.event_time, rng, pair, (:risk_event, i))
        event_t = _sample_time(risk.event_time, event_rng, parent, contact, state)
        _constant_threshold(rng, event_t, 0.0, parent)
        event_t > transmission_time && continue
        release_rng = _risk_stream(risk.release_time, rng, pair, (:risk_release, i))
        release_t = _sample_time(risk.release_time, release_rng, parent, contact, state)
        _constant_threshold(rng, release_t, Inf, parent)
        transmission_time < release_t || continue
        prob_rng = _risk_stream(risk.block_probability, rng, pair, (:risk_probability, i))
        prob = sample_value(risk.block_probability, prob_rng, parent, contact, state)
        prob <= 0.0 && continue
        prob >= 1.0 && return true
        # Drawn from `Bernoulli(prob)` rather than compared against a raw
        # uniform, so `prob` can be a number type a differentiation backend
        # recognises as a distribution parameter (see docs/src/tutorials/
        # inference.md, "Gradients of simulated outcomes") instead of only a
        # `Float64` threshold.
        _draw_decision(stream(rng, pair, (:block, i)), prob) &&
            return true
    end
    return false
end

"""
    transmission_risks(model) -> iterable of risk sources

Ways in which the transmission model itself can stop a contact becoming
infected, applied alongside susceptibility, infectiousness and the
interventions. Only needed when writing a new model. For example, a
metapopulation model in which transmission between two places succeeds only
with some probability returns a source here, so that probability acts on
every contact while the contact is still made (and can still be traced).
Each source defines [`competing_risk`](@ref). Returns none by default.
"""
transmission_risks(::TransmissionModel) = ()

# The outcome of the composed risks for one proposed transmission: it went
# through, it was blocked but the contact still happened, or a source that
# stops the meeting itself blocked it and there was no contact either (see
# `prevents_contact`).
const _NOT_BLOCKED = 0
const _BLOCKED = 1
const _CONTACT_PREVENTED = 2

"""What the risks decide about the `parent` → `contact` transmission at
`transmission_time`: `_NOT_BLOCKED`, `_BLOCKED` where a risk blocked it but the
contact still happened, or `_CONTACT_PREVENTED` where a source that
[`prevents_contact`](@ref EpiBranch.prevents_contact) blocked it. The sources
are the built-in ones (host susceptibility, infector infectiousness, …)
first, then any the model contributes through [`transmission_risks`](@ref),
then the interventions in stack order. The first to block wins the
transmission, but a block by a source that leaves the contact standing does not
hide a later source that prevents the contact. Only such later sources are still
asked.

Every model resolves a transmission through this one function, on each
candidate infection time the race proposes, so an intervention writes one
[`Risk`](@ref) for all of them. The risk's effect on the epidemic still
differs: a single exposure (a branching-process contact, or one a model names
through [`contacts_of`](@ref)) is lost when it is blocked, while a pair that
draws its contacts from a kernel comes round again, as the race redraws its
contact interval, so blocking a fraction of the contacts thins the hazard by
the same fraction. `builtin_blocks` is where the two part company, dropping
four of the built-in sources for a kernel pair: two that cannot apply there,
and the per-individual susceptibility and infectiousness, which the
contact-interval draw already folds in.
Nothing is drawn from the rng unless a risk actually applies."""
function _composed_risks_block(
        state::SimulationState, parent, contact,
        transmission_time, model_risks, interventions,
        builtin_blocks = _builtin_risk_blocks
    )
    level = builtin_blocks(parent, contact, state, transmission_time) ?
        _BLOCKED : _NOT_BLOCKED
    level = _walk_risks(level, model_risks, parent, contact, state, transmission_time)
    return _walk_risks(level, interventions, parent, contact, state, transmission_time)
end

# The sources in order, passing on how far the transmission has been blocked. A
# tuple is walked element by element so each call is resolved when the method
# is compiled; a call through a vector of mixed types is resolved at run time
# instead, which boxes `transmission_time` on every call.
_walk_risks(level, ::Tuple{}, parent, contact, state, transmission_time) = level
@inline function _walk_risks(level, sources::Tuple, parent, contact, state, transmission_time)
    level = _step_risks(level, first(sources), parent, contact, state, transmission_time)
    level == _CONTACT_PREVENTED && return level
    return _walk_risks(level, Base.tail(sources), parent, contact, state, transmission_time)
end
function _walk_risks(level, sources, parent, contact, state, transmission_time)
    for source in sources
        level = _step_risks(level, source, parent, contact, state, transmission_time)
        level == _CONTACT_PREVENTED && return level
    end
    return level
end

# One source's turn. Once the transmission is blocked, only a source that
# prevents the contact is still asked, so a stack without one draws no more than
# before.
@inline function _step_risks(level, source, parent, contact, state, transmission_time)
    if level == _NOT_BLOCKED
        _risk_blocks(source, parent, contact, state, transmission_time) || return level
        return prevents_contact(source) ? _CONTACT_PREVENTED : _BLOCKED
    end
    prevents_contact(source) &&
        _risk_blocks(source, parent, contact, state, transmission_time) &&
        return _CONTACT_PREVENTED
    return level
end

"""Apply attributes function to an individual. No-op for NoAttributes."""
_apply_attributes!(::NoAttributes, rng, ind) = nothing
_apply_attributes!(f, rng, ind) = f(rng, ind)
function _apply_attributes!(builders::Union{Tuple, AbstractVector}, rng, ind)
    for build! in builders
        _apply_attributes!(build!, rng, ind)
    end
    return nothing
end

"""
A population characteristic drawn once per group and shared by every member
of that group, such as a household's reporting probability. The group is
whatever the individual has under `group_key`, set by [`groups`](@ref) or an
earlier entry in `attributes`. Each group's value is drawn when its first
member is created and kept for the rest of the outbreak.

Create one with [`group_attribute`](@ref).
"""
struct GroupAttribute{D}
    key::Symbol
    group_key::Symbol
    propensity::D
    cache::Dict{Any, Any}
end

function _apply_attributes!(attribute::GroupAttribute, rng, ind)
    haskey(ind.state, attribute.group_key) || throw(
        ArgumentError(
            "group_attribute(:$(attribute.key)) needs :$(attribute.group_key) set on an individual " *
                "before it runs; list `groups(n; key = :$(attribute.group_key))`, or " *
                "another attributes function setting that key, ahead of it."
        )
    )
    group = ind.state[attribute.group_key]
    ind.state[attribute.key] = get!(attribute.cache, group) do
        rand(stream(rng, group, attribute.key), resolve(attribute.propensity, ind))
    end
    return nothing
end

"""Attributes for one run. An element that caches per-run draws (a
[`GroupAttribute`](@ref EpiBranch.GroupAttribute)) gets a fresh, empty cache,
so one attributes object can be reused across runs and across threads, each
run drawing its own values. Everything else passes through."""
_fresh_attributes(x) = x
function _fresh_attributes(a::GroupAttribute)
    return GroupAttribute(a.key, a.group_key, a.propensity, Dict{Any, Any}())
end
_fresh_attributes(xs::Union{Tuple, AbstractVector}) = map(_fresh_attributes, xs)
