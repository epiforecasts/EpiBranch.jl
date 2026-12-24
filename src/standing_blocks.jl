"""
    standing_block(source) -> Bool

For intervention authors: whether a block that is certain for an infector and
contact (probability 1) stays in force for good once it applies, for example
permanent immunity. When it does, a continuous-time simulation (households,
networks, `HomogeneousProcess`, `MixingProcess`) stops proposing further
contacts between the
pair. `false` by default.

The [`Risk`](@ref) a source returns cannot say this itself. `competing_risk`
reads the current state, so a block that is certain at one contact may have
lifted by the next (a ward that reopens, a campaign that ends, a quarantine
that expires), and a `Risk` holding plain numbers looks the same in both cases.
Declare `true` only for a source whose certain block, once in force for a pair,
never lifts. A simulation in which a case's infectious period may never end
(no `until` state that every case reaches) needs that declaration to finish;
without it, a certain block raises an `ArgumentError` instead of silently
dropping transmission that could still happen.
"""
standing_block(source) = false
# An abort is recorded on the infector and never withdrawn, so the block it
# composes lasts as long as the infector does.
standing_block(::AbortedInfection) = true
# Whether this particular pair's block is standing is decided by
# `_standing_risk`, from the resolved `Risk`'s own `release_time`: infinite
# when the contact's progression never reaches `:susceptible_again`, and so
# genuinely permanent, finite and not standing otherwise. Declaring it here
# only opts `HostImmunity` into that per-pair check.
standing_block(::HostImmunity) = true
# A dose without `leaky_waning`, with protection that does not end and a scalar
# `leaky_efficacy` of 1 is standing: a protected person's block is certain and
# constant (an all-or-nothing vaccine), and the pair check `_standing_risk`
# still requires the resolved block to be 1. With waning, an end to protection,
# or a protection other than the scalar 1, a later exposure could get a smaller
# block. Such a dose is not declared, nor is an effect of your own.
function standing_block(v::AbstractVaccination)
    effect = vaccine_effect(v)
    effect isa VaccineEffect || return false
    return effect.leaky_waning === nothing && _never_ends(effect.all_or_nothing_duration) &&
        effect.leaky_efficacy isa Real && effect.leaky_efficacy == 1
end

"""
    binding_release(component) -> Bool

For intervention authors: whether the `release_time` this intervention reports
on a [`Risk`](@ref) can be relied on. A block it says ends on day `t` is not
still in force after `t`, and a block it reports as never ending has not lifted
by the next contact. The default is `false`, the cautious answer.

A continuous-time simulation (households, networks, `HomogeneousProcess`,
`MixingProcess`) asks
this where a pair could go on having contacts indefinitely, to tell a block
that ends the pair's
transmission from one it must keep testing contacts against. Without the
declaration such a block raises an error instead of silently dropping
transmission that could still happen, for the reason
[`standing_block`](@ref EpiBranch.standing_block) gives.

The built-in isolation and quarantine declare it, because the periods
[`record_removal!`](@ref EpiBranch.record_removal!) records are only ever added
to. A [`Scheduled`](@ref) intervention that can end withdraws the declaration,
since ending it lifts a block before the release it reported.
"""
binding_release(component) = false
# `susceptible_again_time` is set once, when the contact's natural history
# resolves, and stands until their next infection; nothing moves it in
# between.
binding_release(::HostImmunity) = true

# Whether a resolved risk is certain and already in force at this proposal: its
# `event_time`, a plain number rather than one resampled on each ask, has
# passed, its `block_probability`, also a plain number rather than a waning
# closure that could give a smaller value to a later exposure, is 1, and its
# `release_time` is infinite, a plain number, so the block is not due to lapse.
# Necessary for a standing block but not sufficient, which is what
# `standing_block` adds.
function _standing_risk(risk::Risk, transmission_time)
    return _in_force_certainly(risk, transmission_time) && isinf(risk.release_time)
end

# Whether `source` contributes a standing risk against this pair: it declares
# its certain blocks permanent, and the risk it composes here is such a block.
# Building its `Risk`(s) again reads only stored state and draws nothing from
# the rng, so asking costs nothing beyond the one already-blocked proposal it is
# asked for.
function _any_standing_risk(source, parent, contact, state, transmission_time)
    standing_block(source) || return false
    for risk in _iter_risks(competing_risk(source, parent, contact, state))
        _standing_risk(risk, transmission_time) && return true
    end
    return false
end

# Whether a resolved risk is certain and already in force at this proposal,
# whatever it does later: the weaker half of `_standing_risk`, which adds that
# the block never lapses.
function _in_force_certainly(risk::Risk, transmission_time)
    return risk.event_time isa Real && risk.event_time <= transmission_time &&
        risk.block_probability isa Real && risk.block_probability >= 1.0 &&
        risk.release_time isa Real
end

# The time every certain block now in force against this pair has lapsed, or
# `Inf` where one never does; `nothing` where no certain block is in force, or
# where one of them comes from a source whose reported releases do not bind. A
# pair certainly blocked to that time cannot transmit before it, which is what
# tells the race whether redrawing can terminate.
function _certain_block_release(
        state, parent, contact, transmission_time, model_risks, interventions
    )
    release, ok = _fold_release(
        nothing, (AbortedInfection(), HostImmunity()),
        parent, contact, state, transmission_time
    )
    ok || return nothing
    release, ok = _fold_release(
        release, model_risks, parent, contact, state, transmission_time
    )
    ok || return nothing
    release, ok = _fold_release(
        release, interventions, parent, contact, state, transmission_time
    )
    return ok ? release : nothing
end

# Applies `_certain_release` to each source in turn, stopping at the first whose
# releases do not bind. Tuples are walked element by element, as in
# `_walk_risks`, which resolves each call at compile time.
_fold_release(release, ::Tuple{}, parent, contact, state, transmission_time) = release, true
@inline function _fold_release(
        release, sources::Tuple, parent, contact, state, transmission_time
    )
    release, ok = _certain_release(
        release, first(sources), parent, contact, state, transmission_time
    )
    ok || return release, false
    return _fold_release(
        release, Base.tail(sources), parent, contact, state, transmission_time
    )
end
function _fold_release(release, sources, parent, contact, state, transmission_time)
    for source in sources
        release, ok = _certain_release(
            release, source, parent, contact, state, transmission_time
        )
        ok || return release, false
    end
    return release, true
end

# The release of every certain block `source` has in force, folded into
# `release`, and whether its releases bind at all (`binding_release`). One
# whose do not could be blocking at the next proposal whatever this risk says,
# so nothing it reports can end the pair, and no other source's release can
# speak for it either.
function _certain_release(release, source, parent, contact, state, transmission_time)
    for risk in _iter_risks(competing_risk(source, parent, contact, state))
        _in_force_certainly(risk, transmission_time) || continue
        binding_release(source) || return release, false
        release = release === nothing ? risk.release_time :
            max(release, risk.release_time)
    end
    return release, true
end

# Whether the block just resolved for `parent` → `contact` at `transmission_time`
# will stand for every later proposal on the same edge, so the race can stop
# proposing for the pair instead of redrawing towards a block it already knows
# is certain: true when any risk composed for it — the continuous-time
# built-ins, the model's own, or the interventions' — is a standing risk.
function _permanently_blocked(
        state, parent, contact, transmission_time,
        model_risks, interventions
    )
    return _any_standing(
        _never_skip, (AbortedInfection(), HostImmunity()),
        parent, contact, state, transmission_time
    ) ||
        _any_standing(_never_skip, model_risks, parent, contact, state, transmission_time) ||
        # A `Scheduled` wrapper can still turn its block off later unless the
        # wrapped intervention's protection persists outside the active
        # window (`may_lapse`), so such a risk is never read as standing here,
        # however certain it looks at this one proposal.
        _any_standing(may_lapse, interventions, parent, contact, state, transmission_time)
end

_never_skip(source) = false

# Whether any source not skipped by `skip` contributes a standing risk, walked
# like `_walk_risks` to keep each call resolved at compile time.
_any_standing(skip, ::Tuple{}, parent, contact, state, transmission_time) = false
@inline function _any_standing(
        skip, sources::Tuple, parent, contact, state, transmission_time
    )
    source = first(sources)
    if !skip(source) &&
            _any_standing_risk(source, parent, contact, state, transmission_time)
        return true
    end
    return _any_standing(
        skip, Base.tail(sources), parent, contact, state, transmission_time
    )
end
function _any_standing(skip, sources, parent, contact, state, transmission_time)
    for source in sources
        skip(source) && continue
        _any_standing_risk(source, parent, contact, state, transmission_time) && return true
    end
    return false
end

# Whether the composed risks block `parent` infecting `contact` at the proposed
# `transmission_time`, whether the block stops the meeting itself rather than
# only the infection (see `prevents_contact`), and whether the block is
# permanent (see `_permanently_blocked`). A risk may read the exposure from the
# contact's `infection_time`, but a proposed contact is still susceptible, so it
# holds nothing yet: set it to the proposed time for the resolution, and put it
# back if the contact is blocked, leaving it as it was.
function _proposal_blocked(
        state::SimulationState, parent, contact, transmission_time,
        model_risks, interventions, builtin_blocks = _sellke_builtin_risk_blocks
    )
    previous = contact.infection_time
    previous_clock = state.max_infection_time
    contact.infection_time = transmission_time
    # Scheduled risks use the proposed contact time even when earlier contacts
    # were blocked. Outside this evaluation the clock records accepted infections.
    state.max_infection_time = transmission_time
    level = _composed_risks_block(
        state, parent, contact, transmission_time,
        model_risks, interventions, builtin_blocks
    )
    blocked = level != _NOT_BLOCKED
    permanent = blocked && _permanently_blocked(
        state, parent, contact, transmission_time, model_risks, interventions
    )
    release = blocked && !permanent ?
        _certain_block_release(
            state, parent, contact, transmission_time, model_risks, interventions
        ) : nothing
    state.max_infection_time = previous_clock
    blocked && (contact.infection_time = previous)
    return blocked, level == _CONTACT_PREVENTED, permanent, release
end
