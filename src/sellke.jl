# ── Sellke/Dijkstra continuous-time race ─────────────────────────────
#
# The generic continuous-time competing-risks primitive shared by the
# structure-driven models whose contacts are a finite, depleting set of
# existing nodes (a household clique, say). Members are processed in
# increasing infection-time order; popping the earliest pending infection
# makes it final, because any not-yet-processed infector has a later
# infection time, becomes infectious no earlier, and so reaches it later.

# When the infector becomes infectious: the `from` state's time (the infection
# time itself when the kernel times from :infection, otherwise a state key).
function _window_open(ind::Individual{T}, from::Symbol) where {T}
    return from === :infection ? ind.infection_time :
        _state_real(ind.state, Symbol(from, :_time), T(Inf))
end

# The state keys holding the times of `states`. Building a key concatenates two
# names, which costs more than reading it, so a loop that closes many windows on
# the same states builds the keys once.
_time_keys(states::Tuple) = map(s -> Symbol(s, :_time), states)

# Earliest of the times held under `keys` (Inf if none is set).
function _close_at(ind::Individual{T}, keys) where {T}
    t = T(Inf)
    for key in keys
        t = min(t, _state_real(ind.state, key, T(Inf)))
    end
    return t
end

# ── Interventions and per-contact risks on the race ──────────────────
#
# An intervention's effect on transmission reaches the race through two seams.
# The first is the infectious window: each case is settled as the race pops it
# (`_settle_case!`), its natural history first and then each intervention's
# `resolve_individual!`, and the window is closed at the earliest removal across
# interventions as well as the `until` states. The second is the per-contact
# competing risk (`_sellke_race!` documents which risks apply and when).
#
# On the race a potential transmission *is* a drawn time. A risk is resolved
# against the candidate time when it is popped, not when it was proposed, so a
# dose or an isolation that arrived in between is in force. A blocked contact
# does not transmit, and the pair goes on meeting, its next contact drawn from
# the same kernel conditioned on falling later. The points of such a sequence
# are the points of the hazard `h(t)` of the kernel. Blocking each with
# probability `p` thins it to `(1-p)·h(t)`, and the first contact that gets
# through arrives with survival `S(t)^(1-p)`: the per-exposure reading of a
# leaky vaccine and the rate-multiplier reading of a relative susceptibility. A
# degenerate kernel (`Dirac`) has one contact and a block ends the pair. The
# continuation needs finite remaining integrated hazard, so an opaque risk that
# could reject contacts forever is refused.
#
# Thinning keeps the contact process of a pair in the family the pairwise
# likelihood is written in, with its hazard scaled. A susceptibility in force
# throughout therefore stays representable wherever that family is closed under
# proportional hazards (an exponential contact interval, for one). A risk
# arriving partway through the window, such as an isolation or a dose given by
# a trace, is not representable: the likelihood has no term for a blocked
# contact.
#
# `risk_applies(intervention, route)` selects which risks of an intervention a
# route resolves. The built-in sources return no risk when every multiplier is
# 1, and nothing is then drawn from the rng, so a run without risks reproduces
# the same seeded results.

# Whether `f` has a method for `T` more specific than the fallback defined on
# `base`, i.e. whether a type has implemented a hook itself. With `n`, the
# method must also be callable with exactly `n` arguments (the hook itself
# counted among them). A hook written for `T` with the wrong arity is listed
# by `methods` like one with the right arity, but an exact-arity call never
# resolves to it, and it does not count.
function _has_own_method(f, T::Type, base::Type, n::Union{Int, Nothing} = nothing)
    # `methods` rather than `which`, which finds only a method whose parameters
    # accept `Any`: an intervention that types its hook's arguments, as the style
    # guide asks, has one `which` looks straight past.
    # Julia 1.10 also lists the less specific methods `T` falls back on, so only
    # a method narrower than `base` counts.
    arities = n === nothing ? nothing : (n,)
    return any(methods(f, Tuple{T, Vararg{Any}})) do mm
        # A hook written with every argument variadic has no type here, and
        # says nothing about any one intervention.
        hook = _hook_method(mm, arities)
        hook === nothing && return false
        p, called = hook
        return called && p !== base && p <: base
    end
end

_innermost(iv::AbstractIntervention) = iv

# The `route` of the opening a chosen initial case is seeded through.
const _SEEDED_ROUTE = -1
# The `route` of the opening an arrival comes through.
const _ARRIVAL_ROUTE = -2
# The `route` of the opening a background hazard's infections come through.
const _BACKGROUND_ROUTE = -3

# Where the proposals of a `BackgroundHazard` have got to: the time of the next one, how
# many were drawn, and the summary of the last day one was read on. A proposal
# queued twice runs once, because only the one at `next` does.
mutable struct _BackgroundClock
    next::Float64
    events::Int
    day::Float64
    summary::Any
end

# A run's background hazard and its clock.
struct _Background{H}
    hazard::H
    clock::_BackgroundClock
end
_background_run(::Nothing) = nothing
_background_run(h) = _Background(h, _BackgroundClock(Inf, 0, NaN, nothing))
Base.deepcopy_internal(b::_Background, seen::IdDict) = _Background(
    b.hazard, _BackgroundClock(b.clock.next, b.clock.events, b.clock.day, b.clock.summary)
)

# One case's window on one route: who it is, which route, and when that window
# opened and closes. Every proposal a case makes along a route shares one of
# these, and names it by its index, so the race remembers each proposal in a
# little over a word plus its time.
struct _RouteOpening{T}
    infector::Int
    route::Int
    open_t::T
    close_t::T
end

# Record a proposal to member `k` from opening `w`, due at `t`, and put it in the
# heap when it is that member's earliest.
function _propose!(queue, proposals, head, best, represents, k, w, t, may_block)
    # With nothing to block the contact there is no fallback to keep, so the
    # entry names the opening itself and only an improvement is pushed.
    pid = w
    if may_block
        push!(proposals, _Pending(w, head[k], t, false))
        pid = length(proposals)
        head[k] = pid
    end
    if t < best[k]
        best[k] = t
        represents[k] = pid
        may_block && (proposals[pid] = _queue(proposals[pid]))
        _enqueue!(queue, _Event(t, k, pid))
    end
    return nothing
end

# After a member's earliest contact was blocked, or its proposals were redrawn,
# hand its place to the earliest remaining. Contacts at the same time go to the
# opening made first, as `_propose!` orders them, so the infector does not
# depend on the order the chain was built in. The chosen proposal may still have
# an entry in the heap, from before a later proposal overtook it, in which case
# there is nothing to push.
function _requeue!(queue, proposals, head, best, represents, k)
    pid = 0
    t = oftype(best[k], Inf)
    q = Int(head[k])
    while q != 0
        time = proposals[q].time
        if time < t ||
                (time == t && pid != 0 && proposals[q].opening < proposals[pid].opening)
            t = time
            pid = q
        end
        q = proposals[q].chain
    end
    best[k] = t
    represents[k] = pid
    if pid != 0 && !proposals[pid].queued
        proposals[pid] = _queue(proposals[pid])
        _enqueue!(queue, _Event(t, k, pid))
    end
    return nothing
end

# One proposal: the opening it was made from, the next proposal to the same
# member, when its next contact falls, and whether it has an entry in the heap.
struct _Pending{T}
    opening::Int
    chain::Int
    time::T
    queued::Bool
end
_queue(p::_Pending) = _Pending(p.opening, p.chain, p.time, true)
_dequeue(p::_Pending) = _Pending(p.opening, p.chain, p.time, false)
_at(p::_Pending, t) = _Pending(p.opening, p.chain, t, p.queued)

# The kernel of one pair on the route numbered `route`.
function _route_pair_kernel(rts, route, infector_id, target_id, state)
    return _on_route(
        (_, route_targets) -> _target_kernel(route_targets, infector_id, target_id, state),
        rts, route
    )
end

# The kernel of one pair on one route, asked of the model again. Only a blocked
# contact needs it. A route that finds its own contacts answers through the
# public `route_pair_kernel` instead of being walked for the pair.
function _target_kernel(route_targets, infector_id, target_id, state)
    proposes_own_contacts(route_targets) &&
        return route_pair_kernel(route_targets, infector_id, target_id, state)
    for (tid, kernel) in route_targets(infector_id, state)
        tid == target_id && return kernel
    end
    return nothing
end

# The infector's infectiousness and the target's susceptibility as a rate
# multiplier `m` on the pair kernel, rather than a Bernoulli thin: scaling a
# hazard by `m` turns its survival function S(t) into S(t)^m, so the draw is the
# time whose survival is `U^(1/m)` for `U ~ Uniform(0, 1)`. Both the survival and
# its inverse are taken in logs, at `log(U)/m`: a small multiplier sends
# `U^(1/m)` itself to zero below about 1e-324, and puts it into the range where
# the inverse of a `Gamma` survival raises a `DomainError` long before that,
# while `log(U)/m` stays an ordinary number. `rand(rng, kernel)` is the `m == 1`
# case of the same draw, kept as a fast path since every pair without either
# trait set takes it. `m <= 0` (either trait exactly zero) never transmits, and
# draws nothing.
function _traits_scaled_draw(rng::AbstractRNG, kernel, m::Real)
    m == 1 && return rand(rng, kernel)
    m <= 0 && return oftype(float(m), Inf)
    return _time_at_log_survival(kernel, log(rand(rng)) / m)
end

# The time whose log-survival under `kernel` is `lp`. A kernel with an
# `invlogccdf` of its own answers directly. One without gets Distributions'
# generic method, which rebuilds the argument as `-expm1(lp)` and so reaches
# exactly 1 below `lp ≈ -37`, handing back the top of the support and losing a
# contact that may be well inside the window: `Rayleigh`, a `MixtureModel`, a
# `truncated` or shifted distribution and anything written outside Distributions
# are all in that position. Rather than ask which kernel is which, the answer is
# checked against the kernel's own `logccdf` — specialised far more widely, and
# generic to `log(ccdf(...))` otherwise — and inverted by bisection on it when
# the check fails. That costs one `logccdf` on each scaled draw, and the
# bisection only where a direct answer would be wrong.
function _time_at_log_survival(kernel, lp)
    isfinite(lp) || return oftype(float(lp), Inf)
    t = invlogccdf(kernel, lp)
    isfinite(t) && isapprox(logccdf(kernel, t), lp; rtol = 1.0e-6, atol = 1.0e-12) && return t
    # A kernel whose survival never falls to `lp` (a hazard with a finite
    # total) has answered `Inf` correctly; a named distribution's survival
    # reaches zero at infinity and still goes to the bisection.
    isinf(t) && (infinite_draw_is_final(kernel) || logccdf(kernel, t) > lp) && return t
    return _bisect_log_survival(kernel, lp)
end

"""
    infinite_draw_is_final(kernel) -> Bool

Whether an infinite answer from `invlogccdf(kernel, lp)` is the kernel's own
verdict that the draw never happens (it has mass at infinity). The race then
need not retrace it by bisection. The default is `false`, which suits a named
distribution: its survival reaches zero at infinity, and an infinite
`invlogccdf` there is only a failure to invert. A kernel written outside
the package that inverts by itself and returns `Inf` once its total hazard
is exhausted declares `EpiBranch.infinite_draw_is_final(::MyKernel) = true`.
"""
infinite_draw_is_final(kernel) = false
infinite_draw_is_final(::_CalendarScaledKernel) = true

# Bisect `logccdf`, which decreases in `t`, for the earliest time at or past the
# log-survival `lp`. The bracket starts at the time for a survival the direct
# inverse does get right and grows until the kernel's survival has fallen far
# enough, which a bounded support reaches at once. The loop ends when the two
# ends are adjacent floats, so it is bounded by their exponent range.
function _bisect_log_survival(kernel, lp)
    lo = float(invlogccdf(kernel, max(lp, -30)))
    (isfinite(lo) && logccdf(kernel, lo) >= lp) || (lo = float(minimum(kernel)))
    isfinite(lo) || return oftype(lo, Inf)
    # A kernel whose mass sits at its lower bound, an atom or a censored law,
    # has already fallen past `lp` there, so the bracket lies beyond the answer
    # and bisecting it would land a float late.
    logccdf(kernel, lo) <= lp && return lo
    hi = lo + max(one(lo), abs(lo))
    steps = 0
    while logccdf(kernel, hi) > lp && steps < 2000
        hi = lo + 2 * (hi - lo)
        steps += 1
        isfinite(hi) || return oftype(hi, Inf)
    end
    while true
        mid = lo + (hi - lo) / 2
        (lo < mid < hi) || return hi
        logccdf(kernel, mid) > lp ? (lo = mid) : (hi = mid)
    end
    return
end

# A blocked pair cannot be redrawn when its window never closes, because the
# remaining integrated hazard is then infinite.
const _UNBOUNDED_HAZARD = """
repeated contacts after a blocked proposal require finite remaining \
integrated hazard. Close the infectious or introduction window before the \
kernel survival reaches zero, or encode static protection in the contact \
kernel or host traits. The likely cause is a case whose infectious window \
never closes: either the progression has no terminal transition reaching \
one of `until`'s states, or one is reachable but gated so that some cases \
reach none of them (see `exclusive_probabilities`). A window closed only \
by intervention removal reaches this too when the case's isolation or \
quarantine is due to lapse, since only a removal that stands for the rest \
of the infectious period closes the window by itself. A component whose \
certain block is in force also lands here until it declares \
`binding_release`, which is what lets the race read the release it \
reports."""

# The pair's next contact after the one at `dt`, as a time from the window
# opening: the same `m`-scaled hazard, conditioned on falling later than `dt`.
# Its survival above `dt` is `(S(t)/S(dt))^m`, so one uniform `U` puts the next
# contact at the survival `S(dt)·U^(1/m)` — in logs, `logccdf(kernel, dt) +
# log(U)/m`, for the reason above, a sum of two ordinary numbers whatever the
# multiplier. A kernel whose support ends at or before `dt` has no survival left
# and so no later contact to give: a degenerate (`Dirac`) contact interval is one
# such, offering exactly one contact.
_next_contact(::AbstractRNG, ::Nothing, ::Real, dt, end_dt, certain_until = nothing) = Inf
function _next_contact(
        rng::AbstractRNG, kernel, m::Real, dt, end_dt, certain_until = nothing
    )
    m <= 0 && return Inf
    ls = logccdf(kernel, dt)
    isfinite(ls) || return Inf
    # An opaque risk may block forever. Rejection sampling is supported only
    # when the remaining integrated hazard is finite; a finite time alone is
    # insufficient for a continuous kernel whose support ends in the window.
    #
    # A block known to be certain is the exception, `certain_until` holding when
    # it lapses. Reaching the end of the kernel's own survival, it answers every
    # proposal that could still happen, so the pair is finished rather than
    # resampled; lapsing before then, it leaves contacts it does not block, and
    # the redraws terminate on one of them.
    if !isfinite(logccdf(kernel, end_dt)) && certain_until !== nothing
        return isfinite(logccdf(kernel, certain_until)) ?
            _draw_next_contact(rng, kernel, m, ls, dt) : oftype(ls, Inf)
    end
    isfinite(logccdf(kernel, end_dt)) || throw(ArgumentError(_UNBOUNDED_HAZARD))
    return _draw_next_contact(rng, kernel, m, ls, dt)
end

# One draw at the `m`-scaled survival below `exp(ls)`.
_draw_below(rng::AbstractRNG, kernel, m::Real, ls) =
    _time_at_log_survival(kernel, ls + log(rand(rng)) / m)

function _draw_next_contact(rng::AbstractRNG, kernel, m::Real, ls, dt)
    nxt = _draw_below(rng, kernel, m, ls)
    return nxt > dt ? nxt : Inf
end

# Earliest time any intervention removes `ind` from onward transmission.
function _intervention_removal_time(ind::Individual{T}, interventions) where {T}
    t = T(Inf)
    for iv in interventions
        t = min(t, convert(T, infectious_removal_time(iv, ind))::T)
    end
    return t
end

# The same over the typed tuple of every intervention, using only those
# `applies` marks, with each intervention read at its own concrete type.
# Filtering the interventions per route would leave a vector of the abstract
# type, and `infectious_removal_time` would dispatch at run time.
function _intervention_removal_time(
        ind::Individual{T}, interventions::Tuple, applies::AbstractVector{Bool}
    ) where {T}
    t = T(Inf)
    k = 0
    for iv in interventions
        k += 1
        applies[k] || continue
        t = min(t, convert(T, infectious_removal_time(iv, ind))::T)
    end
    return t
end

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

# Close a window: the earliest of its `until` states' times, the intervention
# removal when the window opted into it, and a post-exposure abort, which ends
# the infection outright and so closes every route, opted in or not — the same
# reach as the `AbortedInfection` risk that blocks each route's transmission
# from that time on. Without this, a route whose only removal state is one an
# abort undoes (see `resolve_transitions!`) never closes, and the rejection
# sampler that redraws a blocked pair's next contact has no bound to redraw
# within.
function _route_close(ind, w::RouteWindow, interventions)
    route_interventions = filter(iv -> risk_applies(iv, w), interventions)
    return _route_close(
        ind, _time_keys(w.window.until), removed_by_interventions(w), route_interventions
    )
end

# The same from what the race reads off each route once: the keys of its
# `until` states and whether it is cut by intervention removal. A window's
# `until` is a tuple of any length, so reading it per case would leave the
# close time's type to be found at run time.
function _route_close(ind, keys, removable::Bool, interventions)
    t = _close_at(ind, keys)
    removable && (t = min(t, _intervention_removal_time(ind, interventions)))
    return min(t, infection_aborted_time(ind))
end

# The race's form of the above: every intervention as a typed tuple, with
# `applies` marking the ones that reach this route.
function _route_close(
        ind, keys, removable::Bool, interventions::Tuple, applies::AbstractVector{Bool}
    )
    t = _close_at(ind, keys)
    removable && (t = min(t, _intervention_removal_time(ind, interventions, applies)))
    return min(t, infection_aborted_time(ind))
end

# The one window of `_sellke_race!`'s `from`/`until`/`targets` shorthand. Reading
# a single-route model's infectious windows back out of a simulation for the
# likelihood uses the same window, and the simulator and the likelihood then
# close each case's window at the same time.
function shorthand_window(from, until)
    return RouteWindow(
        :transmission; from = something(from, :infection),
        until = something(until, ()), kernel = nothing
    )
end

# Whether a continuous-time model honours an intervention. Between the two seams
# these models have — the infectious window and the per-contact competing risk —
# an intervention is honoured when its effect is a removal (perfect isolation
# shortens the window), a per-contact block (leaky isolation, a vaccine's
# protection), or per-individual state written as each individual is initialised or
# as each case is resolved. That covers most of what an intervention does.
# `Scheduled` delegates to its wrapped intervention. The loop exposes the running
# clock and count (see `_settle_case!`), which its time and count gates read
# wherever the wrapped intervention takes effect.

"""
    supplies_contacts(model) -> Bool

Whether a model knows each case's contacts (its offspring, household members
or network neighbours), so that contact tracing, and actions that need a
case's contacts, have people to act on (see
[`trace_contacts!`](@ref EpiBranch.trace_contacts!)). True for the branching,
household, network and mass-action (`HomogeneousProcess`, `MixingProcess`)
processes and for a model written against
[`generate_offspring`](@ref) or [`contacts_of`](@ref). A model with a simulation loop of its own
answers `false` unless it declares otherwise, and one returning `true` must
pass a `contacts` function to [`sellke_race!`](@ref EpiBranch.sellke_race!).
"""
supplies_contacts(model::TransmissionModel) =
    !_has_own_method(simulate_once, typeof(model), TransmissionModel)

# Warn once per run about an intervention that cannot act on a model with a
# simulation loop of its own that names no contacts: one that traces, or
# proposes actions that need a case's contacts.
# Its hooks on the case itself, such as isolating it, still apply.
function _warn_contactless(model, interventions)
    supplies_contacts(model) && return nothing
    names = unique(
        String[
            string(nameof(typeof(_innermost(iv))))
                for iv in interventions
                if _reads_contacts(iv)
        ]
    )
    isempty(names) && return nothing
    @warn "$(nameof(typeof(model))) names no contacts, so $(join(names, ", ")) " *
        "has no contacts to trace or act on. What it does to each case itself " *
        "still applies."
    return nothing
end

# Tracing on the continuous-time path. A case's trace time follows from its own
# timeline, so it can only be stamped once the race has finalised that case —
# which is also the point at which its contacts are known. A neighbour already
# settled, whether infected earlier or finally missed by every proposal that
# reached it, is offered to tracing all the same: its own infection (if any) is
# already final, but its pending outgoing proposals are not, and are checked
# against every intervention's `competing_risk` when they are popped, exactly
# as `_trace_source!` below relies on for a case's own infector. Quarantining a
# settled neighbour this way still blocks what it has not yet gone on to
# transmit, and lets the ring grow through it to its own neighbours in turn —
# the walk below does not stop at one just because it is already settled.
#
# Tracing *backwards*, to the case's own (already-final) infector, is
# `_trace_source!` (in simulation.jl), which `SourceTracing` answers
# `traces_source` for.
#
# A ring (`ContactTracing(depth = 2)` and beyond) grows through every traced
# contact's own neighbours, settled or not. The race walks the model's own
# contact structure breadth-first, and asks `keep_active` which contacts the
# next hop starts from. The depth semantics and the `:_ring_remaining` budget
# behind them stay with `ContactTracing`, so a ring of another shape takes part
# by answering `keep_active` rather than by writing a state key this loop would
# have to recognise.
#
# `visited` stops a node being traced twice by two branches of one walk
# reaching it at once. Across walks nothing is suppressed: a node reached as a
# ring member, which later becomes an infected and eligible case in its own
# right, seeds its own fresh full-radius ring when the race settles it, which
# is the contract `ContactTracing` documents. Whether that second attempt
# happens at all is the eligibility policy's call, not this loop's.
# `tracing` is whether any intervention traces, which the race works out once.
# `contacts` is typed so the call specialises on it: a closure passed through
# unspecialised is put on the heap at every call, which is every settled case.
function _trace_from!(
        state, infector, interventions, contacts::C, pos,
        tracing = any(traces_contacts, interventions), moved = nothing
    ) where {C}
    contacts === nothing && return nothing
    tracing || return nothing
    return _walk_ring!(state, infector, interventions, contacts, pos, moved)
end

# The walk itself, which reports the members it offered to tracing. A ring
# wider than one hop reaches people the settled case does not neighbour, and
# the action layer has to be offered those too; which of them a tracing policy
# actually reached is its own business, and the layer reads that from them.
# A settled member whose isolation the trace moves earlier is added to `moved`.
function _walk_ring!(
        state, infector, interventions, contacts::C, pos, moved = nothing
    ) where {C}
    visited = Set{Int}((infector.id,))
    # Concrete element types keep the `trace_contacts!` calls below statically
    # dispatched; `Individual` alone is a `UnionAll`.
    frontier = typeof(infector)[infector]
    hops = nothing
    while !isempty(frontier)
        src = popfirst!(frontier)
        pending = typeof(infector)[]
        not_before = typeof(infector.infection_time)[]
        timed = false
        for c in contacts(src.id, state)
            cid, t0 = c isa Tuple ? (c[1], c[2]) : (c, -Inf)
            timed |= c isa Tuple
            k = get(pos, cid, 0)
            (k == 0 || cid in visited) && continue
            # A contact tracing reaches is "reached by an intervention" (see
            # `EpiBranch.lazily_populate!`), whether or not transmission ever
            # proposed them one: realise it now, before `trace_contacts!`
            # below can write to it.
            push!(pending, _realised!(state, cid))
            push!(not_before, t0)
        end
        isempty(pending) && continue
        # `src` is the walk's own root only on the first pop; every later one
        # reached the frontier through `keep_active`, so an infected `src`
        # here is a ring member passed through, not a fresh case settling on
        # its own account. `_trace_pair!` reads this to trace from such a
        # `src` as a ring member only, rather than reseeding.
        hopped = src !== infector
        if hopped
            src.state[:_ring_hop] = true
            src.state[:_walk_origin] = infector.id
        end
        isolated_from = moved === nothing ? nothing : map(_recorded_isolation_time, pending)
        for iv in interventions
            if timed
                trace_contacts!(iv, state, src, pending, not_before)
            else
                trace_contacts!(iv, state, src, pending)
            end
        end
        if hopped
            delete!(src.state, :_ring_hop)
            delete!(src.state, :_walk_origin)
        end
        # A contact infected before `src` has settled already, and its
        # interventions were resolved without this trace.
        for ind in pending
            is_settled(state, ind) || continue
            for iv in interventions
                on_late_trace!(iv, ind, state)
            end
        end
        if moved !== nothing
            for (ind, from) in zip(pending, isolated_from)
                is_settled(state, ind) && _recorded_isolation_time(ind) < from &&
                    push!(moved, ind)
            end
        end
        for ind in pending
            push!(visited, ind.id)
        end
        # Which of them the ring grows from is the intervention's call. `is_new`
        # marks contacts a generation step created, and the race has no
        # generations, so it is all false.
        is_new = falses(length(pending))
        nhop = (hops === nothing ? 0 : hops[src.id]) + 1
        for ind in pending
            ind.state[:_walk_hops] = nhop
        end
        for iv in interventions
            for id in keep_active(iv, state, pending, is_new)
                k = get(pos, id, 0)
                k == 0 && continue
                hops === nothing && (hops = Dict{Int, Int}(infector.id => 0))
                haskey(hops, id) && continue
                hops[id] = nhop
                push!(frontier, individuals(state)[id])
            end
        end
        for ind in pending
            delete!(ind.state, :_walk_hops)
        end
    end
    delete!(visited, infector.id)
    return visited
end

"""
Whether `state.transitions` can ever set a finite `susceptible_again_time`,
the one way a continuous-time race is told a settled host becomes a target
again (see [`HostImmunity`](@ref EpiBranch.HostImmunity)). Read from
`state.transitions` rather than taken as a keyword, so every model built on
`_sellke_race!` gets reinfection for free the moment its `progression`
declares a `:susceptible_again` step, with no extra bookkeeping cost where it
does not.

A step is read through [`produced_states`](@ref): the progression allows
reinfection when any step declares `:susceptible_again`, whatever its
`probability`. A custom step that sets `susceptible_again_time` without
declaring the state is ignored.
"""
function _allows_reinfection(state)
    return any(t -> :susceptible_again in produced_states(t), state.transitions)
end

"""
    _sellke_race!(state, members, rng; kwargs...)

The race behind [`sellke_race!`](@ref EpiBranch.sellke_race!), which documents
its keywords. It does not resolve `max_time`, `max_generation` or
`stopping_rules` from the simulation options, nor reconcile the state's
aggregate bookkeeping.
"""
function _sellke_race!(
        state::SimulationState, members::AbstractVector{Int},
        rng::AbstractRNG; interventions = (), kwargs...
    )
    # The interventions and the progression are converted to `Tuple`s once
    # here, and the race runs behind this call. The compiler then resolves
    # the hooks called for every case and every proposal. Everything else
    # that reads `state.transitions` and `interventions` still gets the
    # `Vector`s.
    return _sellke_race_typed!(
        state, members, rng, Tuple(interventions), Tuple(state.transitions);
        interventions, kwargs...
    )
end

# Trace forward from a settled case and back to its infector, then forward again
# from anyone a trace isolated or isolated earlier; those walks can move others
# in turn. Without a tracer there is nothing to collect, and building the list
# would allocate for every settled case. `contacts` is typed to specialise the
# call, because an unspecialised closure argument is heap-allocated on every call.
function _trace_case!(
        state, ind, interventions, contacts::C, pos, tracing, tracing_source
    ) where {C}
    (tracing || tracing_source) || return nothing
    moved = typeof(ind)[]
    traced = _trace_from!(state, ind, interventions, contacts, pos, tracing, moved)
    found = _trace_source!(state, ind, interventions, tracing_source)
    found === nothing || push!(moved, found)
    if !isempty(moved)
        while !isempty(moved)
            retraced = _trace_from!(
                state, popfirst!(moved), interventions, contacts, pos, tracing, moved
            )
            if retraced !== nothing
                traced = traced === nothing ? retraced : union!(traced, retraced)
            end
        end
        # Those walks can reach `ind` before it counts as settled.
        _each(interventions) do iv
            on_late_trace!(iv, ind, state)
            return nothing
        end
    end
    return traced
end

function _sellke_race_typed!(
        state::SimulationState, members::AbstractVector{Int},
        rng::AbstractRNG, typed_interventions::Tuple, typed_transitions::Tuple;
        seed! = nothing, targets = nothing,
        from::Union{Symbol, Nothing} = nothing, until::Union{Tuple, Nothing} = nothing,
        routes = nothing, interventions = (), contacts = nothing, risks = (),
        introduction = nothing, watches = nothing, projections = nothing,
        max_time = Inf, max_generation = typemax(Int), stopping_rules = (),
        recorder::ContactRecorder = NoContactRecorder(), resume = nothing,
        seeded = nothing, arrivals = (), introduced = nothing, transmission = nothing,
        retransmit = false, rebuild = true, background = nothing
    )
    # A model either passes `routes`, a collection of `(RouteWindow, targets)`
    # pairs, or the single-route shorthand `from`/`until`/`targets`. The
    # shorthand's one window opts into intervention removal, which is what a
    # model with no route structure of its own means by isolation. Passing both
    # is an error, because a routed model's windows would silently drop the
    # shorthand's censoring, including intervention removal.
    if routes === nothing
        targets === nothing && throw(
            ArgumentError(
                "_sellke_race! needs either `routes` or the `targets` shorthand"
            )
        )
        rts = ((shorthand_window(from, until), targets),)
    else
        (targets === nothing && from === nothing && until === nothing) ||
            throw(
            ArgumentError(
                "_sellke_race! takes either `routes` or `from`/`until`/`targets`, " *
                    "not both; list the censoring states in each route's `until`"
            )
        )
        rts = routes
    end
    resume === nothing && seed! === nothing && throw(
        ArgumentError("_sellke_race! needs `seed!` unless it is resuming a cut race")
    )
    m = length(members)
    # Candidate times share the state's timing type (a dual under automatic
    # differentiation), so a gradient with respect to a transmission parameter
    # flows through the contact draws into the infection times.
    T = _timetype(state)
    # Resuming a cut race reuses the buffers it left its queue in, rather than
    # a fresh pool entry, so popping continues from exactly where it stopped.
    buffers = resume === nothing ? _take_buffers(T) : resume.buffers
    best = resume === nothing ? fill!(resize!(buffers.best, m), T(Inf)) : buffers.best
    processed = resume === nothing ? fill!(resize!(buffers.processed, m), false) :
        buffers.processed
    pos = _member_positions(members)
    # A route an intervention does not apply to, by `risk_applies`, is neither
    # cut by that intervention's removal nor blocked by the per-contact risks
    # that stand in for one: a household route runs on through an isolation
    # scoped away from it, and blocking every proposal it makes would cut it
    # just as surely. This also lets several interventions share a window
    # removed by interventions while each still only closes the
    # routes it names, as an `OnRoutes`-wrapped one does. A vaccine's
    # protection is no removal, and a vaccinated person is protected at home
    # too, so risks scoped to every route still apply. The model's own risks
    # and the per-individual multipliers always apply, since they belong to
    # the people and the edge.
    introduction_interventions = filter(iv -> risk_applies(iv, nothing), interventions)
    route_interventions = [
        filter(iv -> risk_applies(iv, w), interventions)
            for (w, _) in rts
    ]
    route_applies = [Bool[risk_applies(iv, w) for iv in typed_interventions] for (w, _) in rts]
    close_keys = map(
        ((w, _),) -> Symbol[_time_keys(w.window.until)...], rts
    )
    removable = map(((w, _),) -> removed_by_interventions(w), rts)

    # The host state each route's kernel reads, as the keys it declares through
    # `watched_records`. A route that declares nothing draws from hazards fixed
    # for the run, so its contacts are never redrawn; the race watches the union
    # of the keys the live routes declare, and a key belongs to the routes that
    # declared it, which is how a record that moves reaches only the pairs whose
    # own kernel reads it.
    (;
        watch, snapshot, watched_keys, key_routes, route_projections,
        full_snapshot, live_route, live,
    ) = _race_watch(state, members, rts, watches, projections)
    route_names = Tuple(w.name for (w, _) in rts)

    # A popped entry is final unless the risks block it: every other pending
    # proposal is at a later time, a blocked pair's next contact is later again,
    # and a proposal still to be made opens no earlier than the infection time of
    # a case that has not settled. So the risks are resolved on the pop rather
    # than when the infector settled, against the state as it stands at the
    # candidate time — which is what a contact traced, and dosed, in between
    # depends on.
    #
    # A member whose earliest contact is blocked falls back on its other
    # proposals, so when something can block, every proposal is kept: `proposals`
    # says which opening each was made from, when its next contact falls, and
    # which proposal to the same member comes next in the list `head` starts.
    # Only the member's earliest is in the heap, named by `represents`, and when
    # a contact is blocked the next earliest takes its place.
    #
    # Nothing can block unless the model or an intervention says so — the two
    # per-individual traits are in the draw, not here — and then no member ever
    # falls back, so the lists are not built at all and a heap entry names its
    # opening directly.
    # Whether any per-individual trait is set. Both are constants of the two
    # people, so a race where none is set can leave the target's record alone
    # when it draws — a saving worth having on a dense graph, where that record
    # is a pointer chase per proposal, and on a lazily populated model, where
    # reading it would otherwise realise a node merely proposed a contact (see
    # `EpiBranch.lazily_populate!`). Susceptibility and infectiousness are set
    # only by `state.attributes`, never by an intervention (one changes
    # transmission through the risks it declares instead), so whether either
    # can depart from 1 is a static fact about the model, not the population:
    # `offspring_law_unchanged` already answers `false` for exactly the
    # attributes that can set them away from their neutral value.
    traits = !offspring_law_unchanged(state.attributes)
    # A settled member only ever becomes a target again by going through the
    # same blocked-contact redraw every other risk uses (see `reinfects`
    # below), which needs every proposal kept rather than just each member's
    # earliest. Only members that can be reached more than once can be
    # reinfected: a contact created as it is proposed has a single infector.
    reinfects = _proposal_fallback(members) && _allows_reinfection(state)
    # Lists retain alternatives after a block. A live kernel can redraw a
    # contact, and an introduction can recur even for single-exposure members.
    # A route that checks its own built-in risks (`_route_may_block`) can block
    # a member that another case may still reach.
    blockers = live || reinfects || (
        (introduction !== nothing || _proposal_fallback(members)) && (
            !isempty(risks) || any(has_competing_risk, interventions)
        )
    ) || (_proposal_fallback(members) && any(((_, rt),) -> _route_may_block(rt), rts))
    # A route whose contacts the race checks against built-in risks of its own
    # (`_route_may_block`) checks every proposal too. Where its members cannot
    # fall back (`_Offspring`), it proposes each member once, so a blocked
    # contact has nothing to fall back on and needs no lists.
    checks = blockers || any(((_, rt),) -> _route_may_block(rt), rts)
    # A resumed race keeps the setting it was started with, because its
    # buffers were sized for it. One that kept no proposals to fall back on can
    # still take blocking interventions added on continuation where every route
    # can redraw its contacts from the pause (a listed route always can, a route
    # proposing its own contacts if it is a `resumable_route`). The lists are
    # then rebuilt from those redraws, at no cost to a run that never needs them.
    redraws = resume !== nothing && (retransmit || (blockers && !resume.may_block)) &&
        _proposal_fallback(members) &&
        all(((_, rt),) -> !proposes_own_contacts(rt) || resumable_route(rt), rts)
    may_block = resume === nothing ? blockers : (resume.may_block || redraws)
    resume !== nothing && retransmit && !redraws && throw(
        ArgumentError(
            "the model given at the continuation changes the transmission, but a " *
                "route of the paused race cannot redraw its pending contacts"
        )
    )
    resume !== nothing && blockers && !may_block && throw(
        ArgumentError(
            "a continuation call's `interventions`/`risks` can block contacts, " *
                "but the call that cut the race off kept no fallback proposals " *
                "to block against, and a route of this model cannot redraw its " *
                "contacts from the pause; continue a race with the same model " *
                "it was started with"
        )
    )
    # Whether each of the two `_open_routes!` passes below has a route to
    # open. A model with only one kind of route (every benchmarked model so
    # far) then skips the pass that would open none of them, rather than
    # walking every route only to find none match it.
    self_proposing = any(((_, rt),) -> proposes_own_contacts(rt), rts)
    listed_routes = any(((_, rt),) -> !proposes_own_contacts(rt), rts)
    tracing = any(traces_contacts, interventions)
    tracing_source = any(traces_source, interventions)
    # Whether `_apply_case_actions!` is worth calling on a model that
    # names no contacts: an intervention declaring `needs_contacts = false`
    # (`GroupVaccination`) still has candidates to offer it there.
    acting = filter(proposes_actions, interventions)
    # Those a person a route creates as it goes is offered on creation.
    creating = filter(iv -> !acts_on_population(iv) && !needs_contacts(iv), acting)
    contactless_actions = any(iv -> !needs_contacts(iv), acting)
    # A resumed race keeps every one of these exactly as its last pop left
    # them, rather than starting them fresh: that is its leftover queue.
    # Pulled out into its own function rather than left as an inline branch:
    # inlined, it measurably slowed every case the race settles, resumed or
    # not.
    openings, proposals, head, represents, queue =
        _race_queue_buffers(resume, buffers, may_block, m)
    if redraws && rebuild
        _reset_proposals!(
            queue, proposals, head, best, represents, processed, openings, resume.may_block
        )
    end
    # An admitted action's effect is deferred onto this same queue, as an
    # event naming no member (`0`, which no case position ever is) and
    # indexing `pending_actions` instead of a proposal. `_apply_case_actions!`
    # installs this sink in `state.scratch` for the span of its own call, the
    # only place `acting` is ever offered a case to act on; a dose given
    # upfront to the whole population, or to a contact as it is created,
    # therefore still runs the moment it is admitted. An action timed in a
    # type other than the race's own, such as a dose delay differentiated by
    # a parameter the race's own candidate times do not include, cannot
    # share this queue and runs there and then instead. A `claim!`-only
    # effect, such as a dose's, never needed deferring in the first place,
    # so this restriction never touches it.
    pending_actions = resume === nothing ? empty!(buffers.pending_actions) :
        buffers.pending_actions
    action_sink = (action, admitter) -> begin
        if action.time isa T
            push!(pending_actions, (_DeferredAction(action), admitter))
            _enqueue!(queue, _Event(action.time, 0, length(pending_actions)))
        else
            _fire_action!(admitter, state, action)
        end
        return nothing
    end

    # Set up interventions added on continuation on the existing people.
    if resume !== nothing
        added = Tuple(filter(iv -> !(iv in resume.interventions), interventions))
        if !isempty(added)
            for ind in individuals(state)
                (state.lazy !== nothing && ind === state.lazy.placeholder) && continue
                _initialise!(added, ind, state)
            end
            lazy = state.lazy
            lazy === nothing || (
                state.lazy = _LazyPopulation(
                    lazy.placeholder, (lazy.interventions..., added...), lazy.setup
                )
            )
            _apply_population_actions!(
                state, added, _population_members(members), action_sink
            )
        end
    end
    # An intervention declaring `acts_on_population` needs no case settled to
    # propose its actions, so it is offered every member before the race
    # starts rather than case by case as the race goes; a resumed race already
    # did this on its first call. It runs after the setup of the queue, which
    # the offers of a budgeted campaign use.
    if resume === nothing
        _apply_population_actions!(
            state, interventions, _population_members(members), action_sink
        )
        seed!(best, members, rng)
    end
    # The seeds' own opening: no infector, so nothing about it is ever read.
    resume === nothing && push!(openings, _RouteOpening(0, 0, zero(T), T(Inf)))
    # The chosen initial cases' opening, which the risk check skips: they are
    # infected at the seed whatever the risks.
    if resume === nothing && seeded !== nothing
        push!(openings, _RouteOpening(0, _SEEDED_ROUTE, zero(T), T(Inf)))
        # Like the seeds' own opening, it is never watched, but it takes the
        # slot its position in `openings` implies.
        live && _watch_opening!(watch, 0, false)
    end
    due = introduced !== nothing && _arrivals_due(introduced, max_time)
    if resume === nothing && (!isempty(arrivals) || (due && _queues_arrivals(members)))
        push!(openings, _RouteOpening(0, _ARRIVAL_ROUTE, zero(T), T(Inf)))
        live && _watch_opening!(watch, 0, false)
    end
    if background !== nothing
        isfinite(max_time) || throw(
            ArgumentError("a BackgroundHazard needs a finite time limit: pass `max_time`")
        )
        if resume === nothing
            push!(openings, _RouteOpening(0, _BACKGROUND_ROUTE, zero(T), T(Inf)))
            live && _watch_opening!(watch, 0, false)
        end
    end
    seeded_ids = seeded === nothing ? nothing : Set{Int}(seeded)
    # Proposals a redraw has unlinked, which stay in `proposals` and the heap
    # until they are compacted away.
    orphans = 0
    # The clock of the last pop, each pop at it as how many openings existed
    # then and the member position popped, and the largest such position. The
    # heap orders ties by position, so a pop at `clock` resolves every contact
    # at `clock` to that position or below from the openings existing then.
    clock = T(-Inf)
    pops = Tuple{Int, Int}[]
    passed = 0
    # Whether `max_generation` has suppressed a case's own transmission, so
    # the run finishing with no candidates left is reported as cut off rather
    # than as having reached extinction on its own. A resumed race inherits
    # this from the run it continues.
    capped_generation = resume === nothing ? false : resume.capped_generation
    # What a route needs to propose from an opening (see `_propose_along!`).
    # Every field is bound once and only mutated in place.
    race = (;
        queue, proposals, head, best, represents, processed, pos, state, rng, members,
        openings, watch, snapshot, watched_keys, may_block, max_time, reinfects,
        route_projections, full_snapshot, interventions = typed_interventions,
        creating, buffers, transmission, background,
    )
    # What tracing and the interventions' actions read as a case's contacts. A
    # route that creates contacts as it goes creates a ring member's when the
    # ring reaches it.
    case_contacts = _case_contacts(contacts, rts, race, max_generation)
    if background !== nothing
        # The next proposal may be queued already, or a step of
        # `continue_with_infections!` may have emptied the queue or passed over it.
        # It is then queued again, and only the one at `clock.next` runs. Proposals
        # are memoryless, so one passed over is redrawn from where the run resumes.
        clock = background.clock
        from_t = resume === nothing ? 0.0 : Float64(resume.max_time)
        if resume === nothing || clock.next <= from_t
            clock.next = from_t + _background_gap(race, background)
        end
        _enqueue!(queue, _Event(T(clock.next), 0, -2))
    end
    if resume === nothing
        for t in arrivals
            _enqueue!(queue, _Event(T(t), 0, -1))
        end
        for k in 1:m
            best[k] < Inf || continue
            seeded_time = best[k]
            best[k] = T(Inf)
            _propose!(
                race, k, seeded_ids !== nothing && members[k] in seeded_ids ? 2 : 1,
                seeded_time
            )
        end
    else
        # A route that samples its own contacts rather than listing them
        # (`MassAction`) only drew them up to the race's own time limit where
        # its window never closes, and remembered which group pairs it cut
        # short (see `propose_along`'s `capped`). Resuming redraws exactly
        # those, from the limit the previous call stopped at: the exponential
        # kernel behind mass action is memoryless, so that redraw over the
        # extended window is the same draw as sampling the whole window at
        # once would have been.
        for (ri, (_, route_targets)) in enumerate(rts)
            if redraws
                _redraw_route!(route_targets, race, ri, resume.max_time, traits)
            else
                resume_route!(route_targets, race, ri, resume.max_time, traits)
            end
        end
        if introduced !== nothing
            _resume_arrivals!(
                members, race, rts,
                _arrival_times(introduced, resume.max_time, max_time, rng), live
            )
        end
    end

    while !isempty(queue)
        event = _dequeue!(queue)
        bt, j, p = event.time, event.member, event.ref
        # Pops come in increasing time, so every later infection also falls
        # after `max_time`: those individuals stay uninfected, and the race
        # was cut off rather than reaching extinction on its own. The pop
        # above took this event out of the queue to read its time; put it
        # back before leaving, so a continuation (`simulate`'s continuation
        # method) pops the very same event first rather than losing it.
        if bt > max_time
            _enqueue!(queue, event)
            return _finish_race!(
                rts, race, false, max_time, capped_generation, true,
                contacts, introduction, watches, projections, max_generation, stopping_rules,
                introduced
            )
        end
        # A deferred action's own event: no member settles from it, so it
        # skips the pop bookkeeping below, which is about resolving a case.
        # Running it may admit further actions of its own (an effect's
        # return); those belong on this same queue too, so the sink is
        # reinstalled for the span of executing it.
        if j == 0 && p < 0
            if p == -1
                _arrive!(race, bt)
            elseif p == -2
                race.background === nothing || _background_event!(race, bt)
            else
                _background_infection!(race, bt, -p - 2)
            end
            continue
        end
        if j == 0
            action, admitter = pending_actions[p]
            _with_action_sink(state, action_sink) do
                _fire_action!(admitter, state, action)
            end
            live && (
                orphans = _redraw_if_moved!(
                    orphans, 0, bt, queue, proposals, head, best, represents,
                    snapshot, watched_keys, key_routes, state, members, watch,
                    openings, processed, full_snapshot, route_projections,
                    route_names, pos, rts, pops, passed, rng, reinfects
                )
            )
            continue
        end
        # Only a redraw of a live kernel reads which pops happened at this clock.
        if live
            if bt != clock
                clock = bt
                empty!(pops)
                passed = 0
            end
            push!(pops, (length(openings), j))
            passed = max(passed, j)
        end
        may_block && (proposals[p] = _dequeue(proposals[p]))
        _stale_proposal(members, processed, represents, j, p) && continue
        opening = _event_opening(members, event, openings, proposals, may_block)
        infector_id = opening.infector

        ind = _member!(members, race, j)
        # Set once the progression can reach `:susceptible_again`: `ind` has
        # already settled an earlier episode, so this candidate is a
        # reinfection if `HostImmunity` lets it through below, rather than a
        # first infection. `_proposal_blocked` resolves a risk against `ind`
        # as the candidate it is testing, leaving `ind.infection_time` at `bt`
        # once it decides not to block; the prior episode's own time is saved
        # here so it survives that to reach `InfectionEpisode` below.
        reinfection = processed[j]
        prior_infection_time = reinfection ? ind.infection_time : zero(T)
        # A seeded time is a community introduction when the model gave the race
        # an `introduction`, and an index case otherwise. An introduction is put
        # to the risks that act on the person introduced (susceptibility, a
        # vaccine's protection, the model's own) but not to isolation or
        # quarantine, which stand in for removing an infector that is outside
        # the population here. The person stands in for the infector those
        # risks read. A risk of your own that reads the infector should
        # therefore return nothing when the two are the same individual. An
        # index case is put to no risk at all.
        source = infector_id == 0 ? ind : individuals(state)[infector_id]
        is_seeded = opening.route == _SEEDED_ROUTE
        if infector_id == 0 && !reinfection && get(ind.state, :infection_route, nothing) === :arrival &&
                susceptible_fraction(state, ind) <= 0
            _discard_proposal!(members, best, j)
            continue
        end
        is_background = opening.route == _BACKGROUND_ROUTE
        if checks && !is_seeded && (infector_id != 0 || introduction !== nothing || is_background)
            blocked, prevented, permanent, certain_release = _proposal_blocked(
                state, source, ind, bt, risks,
                opening.route <= 0 ? introduction_interventions :
                    route_interventions[opening.route],
                opening.route <= 0 ? _sellke_builtin_risk_blocks :
                    _on_route((_, rt) -> _route_builtin_blocks(rt), rts, opening.route)
            )
            if blocked && is_background
                # The hazard's next event in the day, if any, is a proposal of its own.
                if may_block
                    proposals[p] = _at(proposals[p], T(Inf))
                    _requeue!(queue, proposals, head, best, represents, j)
                else
                    _discard_proposal!(members, best, j)
                end
                continue
            end
            if blocked
                # The contact did not transmit. The pair goes on meeting unless
                # the block is `permanent`; `recorder` sees every blocked
                # proposal, and a permanent one keeps drawing only if it says
                # the pair's draws still matter (see the `_sellke_race!`
                # docstring).
                # A block that stops the meeting leaves no contact to record, to
                # keep drawing for or to list on the infector.
                prevented && opening.route > 0 && _on_route(
                    (_, rt) -> _withdraw_contact!(rt, race, source, ind), rts, opening.route
                )
                keeps_drawing = !prevented && _logs_blocked(members, source, ind) &&
                    records_contacts(recorder, source, ind, state, bt)
                if !blockers
                    _discard_proposal!(members, best, j)
                    continue
                end
                if permanent && !keeps_drawing
                    proposals[p] = _at(proposals[p], T(Inf))
                else
                    if opening.route <= 0
                        source_ext, close_t = introduction
                        kernel = community_introduction_law(source_ext, members[j], ind)
                        open_t = zero(T)
                        mult = ind.susceptibility
                    else
                        # Which route's targets to ask is known only at run time,
                        # so the routes are walked rather than indexed: indexing a
                        # tuple of routes with a running value would put the whole
                        # tuple on the heap, once per race.
                        kernel = _route_pair_kernel(
                            rts, opening.route, infector_id,
                            members[j], state
                        )
                        open_t = opening.open_t
                        close_t = opening.close_t
                        mult = source.infectiousness * ind.susceptibility
                    end
                    nxt = open_t + _next_contact(
                        stream(rng, (infector_id, members[j]), (:contact, opening.route)),
                        kernel, mult, bt - open_t, close_t - open_t,
                        certain_release === nothing ? nothing :
                            certain_release - open_t
                    )
                    proposals[p] = _at(proposals[p], nxt < close_t ? nxt : T(Inf))
                end
                _requeue!(queue, proposals, head, best, represents, j)
                continue
            end
        end
        processed[j] = true
        _settled_proposal!(members, j)
        if reinfects
            # Anyone else still meeting `ind` — a household-mate whose own
            # proposal to them lost this race — gets a chance to redraw
            # towards `ind`'s next `susceptible_again_time` rather than being
            # abandoned: the entry this candidate used is retired, and the
            # chain's next earliest, if any, takes its place in the heap.
            proposals[p] = _at(proposals[p], T(Inf))
            _requeue!(queue, proposals, head, best, represents, j)
            # The community hazard made its one introduction attempt at the
            # seed, before anyone was settled; a settled member needs a fresh
            # one armed for them, on the same memoryless schedule, to be
            # reachable again after this episode.
            if introduction !== nothing
                source_ext, close_t = introduction
                kernel = community_introduction_law(source_ext, members[j], ind)
                nxt = _next_contact(rng, kernel, ind.susceptibility, bt, close_t)
                nxt < close_t &&
                    _propose!(queue, proposals, head, best, represents, j, 1, nxt, true)
            end
        end
        if reinfection
            ind.infection_time = prior_infection_time
            close_episode!(ind, InfectionEpisode(ind))
            # `ind` is the case being processed again, so `is_settled` must
            # go back to false until this new episode's own call to
            # `_apply_case_actions!` below marks it settled afresh.
            ind.state[:_settled] = false
        end

        ind.infection_time = bt
        ind.state[:infected] = true
        ind.state[:index] = infector_id == 0
        if infector_id != 0
            infector = individuals(state)[infector_id]
            ind.parent_id = infector.id
            ind.generation = infector.generation + 1
            ind.chain_id = infector.chain_id
            # This pair may have been logged earlier from a non-permanent
            # block that `recorder` was asked to keep drawing; it infected
            # after all, so that logged exposure is retracted.
            _retract_contact!(recorder, infector, ind, state)
            # Only a model with named routes reports one. The single-window
            # shorthand has one window covering the whole model, so its name
            # identifies the model, where `:infection_route` is meant to
            # identify the setting a case was infected in.
            _on_route(
                (w, rt) -> _record_infection!(rt, infector, ind, w, routes !== nothing),
                rts, opening.route
            )
        elseif is_seeded
            ind.state[:seeded] = true
        elseif opening.route == _ARRIVAL_ROUTE
            ind.state[:infection_route] = :arrival
        elseif is_background
            ind.state[:infection_route] = :background
        elseif introduction !== nothing
            ind.state[:infection_route] = :external
        end
        # The infection time is now fixed, so an intervention whose effect
        # depends on the exposure the race chose can settle it (see
        # `on_infection_settled!`), before the onset derived from it or any
        # transition reads it.
        _each(typed_interventions) do iv
            on_infection_settled!(iv, ind, state, rng)
            return nothing
        end
        # A pre-created node has no infection time, and so no onset, until now.
        # Derive the onset from the infection time before transitions and
        # interventions, such as onset-triggered isolation, read it.
        _set_onset_from_incubation!(ind)
        # Cases are popped in increasing infection time: this case's infection
        # time is the clock, and it is the next case in sequence, unless it is
        # a reinfection of someone already counted: `cumulative_cases` counts
        # people, not episodes, as the post-loop reconcile
        # (`_reconcile_sellke_bookkeeping!`) does, so a reinfection leaves the
        # count unchanged.
        _settle_case!(
            state, ind, typed_interventions, typed_transitions,
            reinfection ? state.cumulative_cases : state.cumulative_cases + 1
        )
        # `_settle_case!` has just brought `state.cumulative_cases`,
        # `max_infection_time` and `current_generation` up to this case, which
        # is what a rule not already captured by `max_time`/`max_generation`
        # reads; ending here rather than after this case transmits matches
        # `MaxCases` stopping at the first `n` infections in time.
        _any_stop(stopping_rules, state) &&
            return _finish_race!(
            rts, race, false, bt, capped_generation, false,
            contacts, introduction, watches, projections, max_generation, stopping_rules,
            introduced
        )
        # A route that creates its contacts as it goes creates this case's now,
        # so that tracing and the interventions' actions can reach them.
        # Unrolled over `rts` rather than looped over (see `_mint_all!`), for
        # the reason given there.
        _mint_all!(rts, race, ind, max_generation)
        # `state.attributes` is not the only way a person's susceptibility or
        # infectiousness can leave its neutral value of 1: an intervention's
        # own `resolve_individual!`/`on_infection_settled!` can set either
        # field directly too (`transmission_traits`'s own docstring
        # recommends exactly this for rules it doesn't cover). `ind` has
        # just resolved its own, so folding it in here, rather than scanning
        # every member for it upfront, catches the change before this case's
        # own contacts are proposed below, at the cost of one comparison per
        # settled case rather than one per member of the population.
        traits |= ind.susceptibility != 1 || ind.infectiousness != 1
        # A route that proposes its own contacts (`proposes_own_contacts`) has
        # nothing for tracing to read until it opens. It therefore opens here,
        # before tracing, rather than with the rest below, so tracing reads
        # back the same proposals this case's own transmission will use. Such
        # a route never watches host records (`_propose_along!` refuses a live
        # one), so opening it ahead of this case's own actions does not take
        # from the later routes below anything they still need from those
        # records. A model with no such route (`self_proposing`, computed
        # once above) skips this pass outright, rather than walking every
        # route only to find none of them match it.
        open_ctx = (;
            race, ind, members, openings, j, max_generation, close_keys,
            removable, watch, live, live_route, route_projections,
            full_snapshot, traits, interventions = typed_interventions, route_applies,
        )
        self_proposing && (
            capped_generation = _open_routes!(rts, open_ctx, capped_generation, true)
        )
        # `traced` is assigned once because the closure below captures it, and
        # reassigning a captured variable boxes it on every settled case.
        traced = _trace_case!(
            state, ind, typed_interventions, case_contacts, pos, tracing, tracing_source
        )
        # A model with nothing in `acting` never calls `admit_actions!`
        # inside `_apply_case_actions!`. Installing the sink anyway, a
        # `Dict{Any, Any}` write and delete per settled case, would cost
        # every case for a feature it never uses.
        if contacts !== nothing || contactless_actions
            if isempty(acting)
                _apply_case_actions!(
                    state, ind, acting, members, processed, case_contacts, pos, traced
                )
            else
                _with_action_sink(state, action_sink) do
                    _apply_case_actions!(
                        state, ind, acting, members, processed, case_contacts, pos, traced
                    )
                end
            end
        end

        # Only a live kernel whose host records actually moved needs its pending
        # contacts redrawn. Resolving a case usually leaves every record alone —
        # a policy applies to one case out of hundreds — and then the contacts
        # already drawn still come from the hazards in force, so the race takes
        # the ordinary path. Either way this case's own openings are drawn
        # inline below, from the records as they now stand.
        live && (
            orphans = _redraw_if_moved!(
                orphans, j, bt, queue, proposals, head, best, represents,
                snapshot, watched_keys, key_routes, state, members, watch,
                openings, processed, full_snapshot, route_projections,
                route_names, pos, rts, pops, passed, rng, reinfects
            )
        )

        # Each route opens and closes on its own states, so a case can still be
        # transmitting on one while another has been cut. A route whose `from`
        # state was never reached contributes nothing, which is how a survivor
        # never materialises funeral contacts. Unrolled over `rts` rather than
        # looped over (see `_open_routes!`), for the reason given there. Skipped
        # when every route proposes its own contacts (`listed_routes`), for the
        # reason given above the early pass.
        listed_routes && (
            capped_generation = _open_routes!(rts, open_ctx, capped_generation, false)
        )
    end
    return _finish_race!(
        rts, race,
        !capped_generation && !due &&
            !any(((_, route_targets),) -> _pending_beyond(route_targets, race), rts),
        race.max_time, capped_generation, !capped_generation,
        contacts, introduction, watches, projections, max_generation, stopping_rules,
        introduced
    )
end

# Let each route tidy up what the race left undecided when it ended at
# `stop_t`, then report whether the race reached extinction. Only a race cut
# off by `max_time` (or, short of that, mass action still owed a redraw past
# it) leaves a queue safe to pop further. That race alone keeps it on
# `state`, as a [`_RaceContinuation`](@ref), for [`simulate`](@ref)'s
# continuation method to resume. Extinction, a stopping rule, or
# `max_generation` has already let through everything up to its own cap, and
# popping on would let through more. Each of those clears the continuation
# and returns the buffers to the pool.
#
# `contacts`/`introduction`/`watches`/`projections`/`max_generation`/
# `stopping_rules` are only needed for the `_RaceContinuation` built below, so
# they are threaded through as plain arguments rather than stored on `race`
# itself: `race` is passed to every route and intervention hook in the race's
# hot loop, and keeping these fields on it there measurably slowed every one
# of those calls.
function _finish_race!(
        rts, race, extinct, stop_t, capped_generation, cut_by_max_time,
        contacts, introduction, watches, projections, max_generation, stopping_rules,
        introduced
    )
    for (_, route_targets) in rts
        _finish!(route_targets, race, stop_t, extinct, cut_by_max_time)
    end
    if extinct || !cut_by_max_time
        race.state.continuation = nothing
        _return_buffers!(race.buffers)
    else
        # A route reporting a pending window but no working `resume_route!`
        # would otherwise lose its leftover contacts without warning the
        # moment `simulate(model, state; max_time)` resumes this race.
        for (_, route_targets) in rts
            _pending_beyond(route_targets, race) && !resumable_route(route_targets) &&
                throw(
                ArgumentError(
                    "route `$(nameof(typeof(route_targets)))` reports pending_beyond " *
                        "but has no matching `resume_route!`, so the contacts its " *
                        "capped window still owes cannot be redrawn on resume; " *
                        "`simulate(model, state; max_time)` cannot continue this race"
                )
            )
        end
        # `stop_t` is `max_time` as the caller gave it, a plain `Float64`
        # even under automatic differentiation; converted to the state's own
        # timing type to match `race.buffers`, so the two share one type
        # parameter in `_RaceContinuation`.
        race.state.continuation = _RaceContinuation(
            rts, race.members, contacts, introduction, watches,
            projections, max_generation, stopping_rules,
            capped_generation, convert(_timetype(race.state), stop_t), race.buffers,
            race.may_block, cut_by_max_time, race.interventions, race.transmission,
            introduced, race.background
        )
    end
    return extinct
end
_finish!(route_targets, race, stop_t, extinct, cut_by_max_time) = nothing

_queues_arrivals(members) = true
function _resume_arrivals!(members, race, rts, times, live)
    T = eltype(race.best)
    if !isempty(times) && !any(o -> o.route == _ARRIVAL_ROUTE, race.openings)
        push!(race.openings, _RouteOpening(0, _ARRIVAL_ROUTE, zero(T), T(Inf)))
        live && _watch_opening!(race.watch, 0, false)
    end
    for t in times
        _enqueue!(race.queue, _Event(T(t), 0, -1))
    end
    return nothing
end

# A fresh race starts these empty (sized to `m`, or to nothing where
# `may_block` lets the race skip them); a resumed one keeps them exactly as
# its last pop left them, its leftover queue.
function _race_queue_buffers(resume, buffers, may_block, m)
    resume === nothing && return (
        empty!(buffers.openings), empty!(buffers.proposals),
        fill!(resize!(buffers.head, may_block ? m : 0), 0),
        fill!(resize!(buffers.represents, m), 0), empty!(buffers.queue),
    )
    return buffers.openings, buffers.proposals, buffers.head, buffers.represents, buffers.queue
end

# Start the proposal lists afresh for a resumed race. `represents` indexes
# `proposals` if the race kept lists (`lists`), else `openings`.
function _reset_proposals!(
        queue, proposals, head, best, represents, processed, openings, lists
    )
    T = eltype(best)
    actions = Any[]
    _each_event(event -> event.member == 0 && push!(actions, event), queue)
    empty!(queue)
    kept = Tuple{Int, Int, T}[]
    for k in eachindex(best)
        w = represents[k]
        (processed[k] || w == 0) && continue
        o = lists ? proposals[w].opening : w
        # A background hazard's draws are the continuation's to make.
        (openings[o].infector != 0 || openings[o].route == _BACKGROUND_ROUTE) && continue
        push!(kept, (k, o, best[k]))
    end
    empty!(proposals)
    resize!(head, length(best))
    fill!(head, 0)
    fill!(best, T(Inf))
    fill!(represents, 0)
    foreach(event -> _enqueue!(queue, event), actions)
    for (k, w, t) in kept
        _propose!(queue, proposals, head, best, represents, k, w, t, true)
    end
    return nothing
end

# Redraw every contact `route_targets` has still to propose after `old_max_time`,
# whatever the last call kept or discarded: the contacts of each case whose
# window reaches past it. A contact before it was settled. A route proposing
# its own contacts has a memoryless kernel, as `resume_route!` relies on for a
# window that was cut, so its contacts are drawn afresh from the pause. A
# listed route draws each pair's contact from its own kernel conditional on
# falling after the time elapsed since the window opened: a proposal that had
# not happened by the pause is only known to come later, whatever the kernel.
function _redraw_route!(route_targets, race, ri, old_max_time, traits)
    (; buffers, members) = race
    T = typeof(old_max_time)
    opened = Dict{Int, T}()
    for idx in 1:length(buffers.openings)
        opening = buffers.openings[idx]
        opening.route == ri || continue
        opened[opening.infector] = min(get(opened, opening.infector, T(Inf)), opening.open_t)
    end
    seen = Set{Int}()
    for idx in 1:length(buffers.openings)
        opening = buffers.openings[idx]
        (opening.route == ri && opening.close_t > old_max_time) || continue
        infector_id = opening.infector
        (infector_id == 0 || infector_id in seen) && continue
        push!(seen, infector_id)
        open_t = max(old_max_time, opened[infector_id])
        opening_id = _store_opening!(
            members, buffers.openings, infector_id, ri, open_t, opening.close_t
        )
        if proposes_own_contacts(route_targets)
            _propose_along!(
                route_targets, race, infector_id, opening_id, open_t,
                opening.close_t, traits, false, ri, true
            )
        else
            _propose_after!(
                route_targets, race, infector_id, opening_id, opened[infector_id],
                old_max_time, opening.close_t, traits, ri
            )
        end
    end
    return nothing
end

# The listed route's pairs of `infector_id` still uninfected, each given a
# contact time after `paused`. The scaled draw of `_traits_scaled_draw`
# conditional on exceeding the elapsed time `a` takes the log-survival
# `log(U) / m + logccdf(kernel, a)`, as the survival is `S(t)^m`.
function _propose_after!(
        route_targets, race, infector_id, opening_id, open_t, paused, close_t, traits, ri
    )
    (; state, rng, pos, processed) = race
    infector = individuals(state)[infector_id]
    elapsed = max(paused - open_t, zero(paused))
    for (target_id, kernel) in route_targets(infector_id, state)
        k = get(pos, target_id, 0)
        (k == 0 || processed[k]) && continue
        m = traits ?
            infector.infectiousness * _realised!(state, target_id).susceptibility : 1
        m <= 0 && continue
        pair_rng = stream(rng, (infector_id, target_id), (:redraw, ri, paused))
        lp = log(rand(pair_rng)) / m + logccdf(kernel, elapsed)
        cand = open_t + _time_at_log_survival(kernel, lp)
        cand < close_t || continue
        _propose!(race, k, opening_id, cand)
    end
    return nothing
end

# Whether any of the stopping rules ends the run now.
function _any_stop(rules, state)
    for rule in rules
        _should_stop(rule, state) && return true
    end
    return false
end

# What a race grows as it runs, kept by each task for its next race. A large
# outbreak grows these to hundreds of thousands of entries, and growing them
# afresh on every run allocates enough to set off a garbage collection that
# walks every person of the outbreak, several times a run. A race that throws
# leaves its buffers to be collected, and the next race starts new ones.
struct _RaceBuffers{T <: Real}
    queue::_EventQueue{T}
    best::Vector{T}
    processed::BitVector
    represents::Vector{Int}
    head::Vector{Int}
    openings::Vector{_RouteOpening{T}}
    proposals::Vector{_Pending{T}}
    pending_actions::Vector{Tuple{_DeferredAction, AbstractIntervention}}
end
function _RaceBuffers{T}() where {T}
    return _RaceBuffers{T}(
        _EventQueue{T}(), T[], falses(0), Int[], Int[], _RouteOpening{T}[], _Pending{T}[],
        Tuple{_DeferredAction, AbstractIntervention}[]
    )
end

function Base.deepcopy_internal(b::_RaceBuffers, seen::IdDict)
    return typeof(b)(
        Base.deepcopy_internal(b.queue, seen),
        Base.deepcopy_internal(b.best, seen),
        Base.deepcopy_internal(b.processed, seen),
        Base.deepcopy_internal(b.represents, seen),
        Base.deepcopy_internal(b.head, seen),
        copy(b.openings),
        Base.deepcopy_internal(b.proposals, seen),
        Base.deepcopy_internal(b.pending_actions, seen)
    )
end

_take_buffers(::Type{T}) where {T} = _take_pooled!(_RaceBuffers{T})
_return_buffers!(b::_RaceBuffers) = _return_pooled!(b)

"""
    _RaceContinuation

A race cut off by `max_time`, a stopping rule or `max_generation`, kept on
[`SimulationState`](@ref)'s `continuation` field so [`simulate`](@ref)'s
continuation method can resume where it stopped: the routes it was running,
with whatever bookkeeping a route keeps on itself (such as `MassAction`'s
cut group pairs), the members it raced over, its `contacts`/`introduction`/
`watches`/`projections`, the case and generation caps besides `max_time`
itself, and the buffers its queue and every other pending proposal live in.
`transmission` is what the transmission of the model was built from. `may_block`
is kept too, because it sized those buffers: a continuation call
whose `interventions`/`risks` would recompute it differently is refused
rather than indexing buffers sized for the old value. `cut_by_max_time` is
`false` when a stopping rule or `max_generation` ended the race rather than
`max_time`: everything up to that cap has already been let through.
[`simulate`](@ref)'s continuation method leaves such a race alone rather
than popping its leftover queue further.
"""
struct _RaceContinuation{T <: Real, RT, M, C, I, W, J, SR} <: AbstractRaceContinuation
    rts::RT
    members::M
    contacts::C
    introduction::I
    watches::W
    projections::J
    max_generation::Int
    stopping_rules::SR
    capped_generation::Bool
    max_time::T
    buffers::_RaceBuffers{T}
    may_block::Bool
    cut_by_max_time::Bool
    interventions::Tuple
    transmission::Any
    introduced::Any
    background::Any
end

# A copy shares the interventions and the transmission, because a continued run
# finds interventions by identity. Routes that are functions are shared with
# their windows, which hold the network and kernel. `contacts` is shared when
# every route is a function. Otherwise routes and `contacts` are copied
# together so that they see the same route state.
function Base.deepcopy_internal(c::_RaceContinuation, seen::IdDict)
    stateless = all(r -> r[2] isa Function, c.rts)
    rts = map(c.rts) do (window, route)
        route isa Function ? (window, route) :
            (Base.deepcopy_internal(window, seen), Base.deepcopy_internal(route, seen))
    end
    return typeof(c)(
        rts,
        Base.deepcopy_internal(c.members, seen),
        stateless ? c.contacts : Base.deepcopy_internal(c.contacts, seen),
        Base.deepcopy_internal(c.introduction, seen),
        Base.deepcopy_internal(c.watches, seen),
        Base.deepcopy_internal(c.projections, seen),
        c.max_generation,
        Base.deepcopy_internal(c.stopping_rules, seen),
        c.capped_generation,
        c.max_time,
        Base.deepcopy_internal(c.buffers, seen),
        c.may_block,
        c.cut_by_max_time,
        c.interventions,
        c.transmission,
        Base.deepcopy_internal(c.introduced, seen),
        Base.deepcopy_internal(c.background, seen)
    )
end

# One of this task's spare objects of type `B`, or a new one. Each race takes
# its own, so two races never share one.
function _take_pooled!(::Type{B}) where {B}
    pool = get!(() -> B[], task_local_storage(), B)::Vector{B}
    return isempty(pool) ? B() : pop!(pool)
end
function _return_pooled!(b::B) where {B}
    pool = get(task_local_storage(), B, nothing)
    pool === nothing || push!(pool::Vector{B}, b)
    return nothing
end

# Fixed-population members can have competing proposals and retain route openings.
_discard_proposal!(members, best, j) = (best[j] = oftype(best[j], Inf))
_settled_proposal!(members, j) = nothing
_stale_proposal(members, processed, represents, j, p) = represents[j] != p
_event_opening(members, event, openings, proposals, may_block) =
    openings[may_block ? proposals[event.ref].opening : event.ref]
function _store_opening!(members, openings, infector, route, open_t, close_t)
    push!(openings, _RouteOpening(infector, route, open_t, close_t))
    return length(openings)
end

# Whether a blocked contact can have another proposal to try. Members in a
# fixed population can be reached along several edges or repeated contacts.
_proposal_fallback(members) = true
# The members offered actions for the whole population before the race starts.
_population_members(members) = members
# Whether a blocked proposal from `source` to `ind` is offered to the recorder.
# Members created as contacts are already listed as their infector's contacts,
# blocked or not.
_logs_blocked(members, source, ind) = true

# Draw `n` distinct people from `1:N` in memory proportional to `n` (Floyd's
# algorithm). `randperm(rng, N)` would allocate the whole population to seed a
# few cases in it.
function _distinct_draw(rng::AbstractRNG, N::Integer, n::Integer)
    rng = stream(rng, :seeds, :initial_cases)
    chosen = Set{Int}()
    sizehint!(chosen, n)
    for j in (N - n + 1):N
        t = rand(rng, 1:j)
        push!(chosen, t in chosen ? j : t)
    end
    return collect(chosen)
end

function _arrive!(race, t)
    processed = race.processed
    k = 0
    for _ in 1:16
        c = rand(race.rng, eachindex(processed))
        processed[c] || (k = c; break)
    end
    if k == 0
        free = findall(!, processed)
        isempty(free) && return nothing
        k = rand(race.rng, free)
    end
    arrival = findfirst(o -> o.route == _ARRIVAL_ROUTE, race.openings)
    return _propose!(race, k, arrival, t)
end

# The time to the next proposal of the background hazard: proposals are at the
# bound on the rate per person, for every member; most are thinned away below.
function _background_gap(race, bg)
    rng = stream(race.rng, (:background, :gap), bg.clock.events)
    bg.clock.events += 1
    return randexp(rng) / (Float64(bg.hazard.rate) * length(race.processed))
end

# A proposal of the background hazard at time `t`: a member drawn at random, kept
# with the share the hazard gives it that day, and proposed an infection if kept. The
# next proposal is queued. The summary is read on the first proposal of a day that
# reaches an uninfected person, and no person is read other than the one drawn.
function _background_event!(race, t)
    bg = race.background
    time = Float64(_time_value(t))
    time == bg.clock.next || return nothing
    T = eltype(race.best)
    rng = stream(race.rng, (:background, :person), bg.clock.events)
    k = rand(rng, eachindex(race.processed))
    u = rand(rng)
    bg.clock.next = time + _background_gap(race, bg)
    _enqueue!(race.queue, _Event(T(bg.clock.next), 0, -2))
    race.processed[k] && return nothing
    ind = _member!(race.members, race, k)
    day = floor(time)
    if bg.clock.day != day
        bg.clock.day = day
        bg.clock.summary = _background_summary(bg.hazard, race.state, day)
    end
    u < _background_share(bg.hazard, ind, day, bg.clock.summary) || return nothing
    opening = findfirst(o -> o.route == _BACKGROUND_ROUTE, race.openings)
    return _propose!(race, k, opening, T(time))
end

# An infection of member `id` by the background hazard at time `t`, for a step
# of `continue_with_infections!` that has drawn it.
function _background_infection!(race, t, id)
    opening = findfirst(o -> o.route == _BACKGROUND_ROUTE, race.openings)
    return _propose!(race, race.pos[id], opening, t)
end

# Each member's position in `members`, by id.
_member_positions(members) = Dict{Int, Int}(id => k for (k, id) in enumerate(members))
# A fixed population numbered consecutively needs no table, because the
# position is the id less the first id. A table cost time and memory in
# proportion to the population on every run.
_member_positions(members::AbstractUnitRange{Int}) = _RangePositions(first(members), last(members))

struct _RangePositions
    first::Int
    last::Int
end
Base.get(p::_RangePositions, id::Integer, default) =
    p.first <= id <= p.last ? id - p.first + 1 : default
function Base.getindex(p::_RangePositions, id::Integer)
    p.first <= id <= p.last || throw(KeyError(id))
    return id - p.first + 1
end

# Call `f(window, route_targets)` on the route numbered `route`. A tuple of routes
# is walked rather than indexed, since indexing it with a running value would
# put the whole tuple on the heap.
_on_route(f::F, rts::AbstractVector, route) where {F} = f(rts[route]...)
_on_route(f::F, ::Tuple{}, route, ri = 1) where {F} = throw(BoundsError())
function _on_route(f::F, rts::Tuple, route, ri = 1) where {F}
    ri == route && return f(first(rts)...)
    return _on_route(f, Base.tail(rts), route, ri + 1)
end

# Call `_mint!`, which draws a route's own contacts for a case as it settles,
# on every route rather than one at a time. A generated function unrolls over
# `rts`'s literal length instead of looping over it or recursing through
# `Base.tail`: a `for` loop over routes of more than one type (a different
# offspring law, kernel or `until`, say) reads every visit through their
# common supertype and boxes it, and recursion deep enough to cover a few
# dozen routes defeats the compiler's inlining budget and falls back to that
# same boxing. Code indexing each route by its literal position avoids both,
# specialising every visit on its own route's concrete type regardless of how
# many routes there are or how many share a type.
@generated function _mint_all!(rts::Tuple, race, ind, max_generation)
    body = Expr(:block)
    for i in 1:length(rts.parameters)
        push!(body.args, :(_mint!(rts[$i][2], race, ind, max_generation)))
    end
    push!(body.args, nothing)
    return body
end

# Open every route a settling case reaches and offer its targets a proposal,
# unrolled over `rts`'s literal length for the same reason `_mint_all!` is.
# `ctx` bundles what every route reads alike, and `capped` threads the "cut
# off by `max_generation`" flag through the unrolled calls. `only_proposing`
# restricts the pass to routes that propose their own contacts, or to every
# other route, so a route that finds its own contacts can be opened before
# tracing runs (see the call in `_sellke_race!`) without opening any route
# twice.
@generated function _open_routes!(rts::Tuple, ctx, capped, only_proposing)
    body = Expr(:block)
    for i in 1:length(rts.parameters)
        push!(
            body.args,
            :(capped = _open_route!(rts[$i][1], rts[$i][2], $i, ctx, capped, only_proposing))
        )
    end
    push!(body.args, :(return capped))
    return body
end

function _open_route!(w, route_targets::R, ri, ctx, capped, only_proposing) where {R}
    proposes_own_contacts(route_targets) == only_proposing || return capped
    (;
        race, ind, members, openings, j, max_generation, close_keys, removable,
        watch, live, live_route, route_projections, full_snapshot, traits,
        interventions, route_applies,
    ) = ctx
    # Read from the state. Stored in `ctx` as a value, the type is only a
    # `DataType` and the `convert` below would dispatch at run time.
    T = _timetype(race.state)
    open_t = _route_open(route_targets, ind, w)
    isfinite(open_t) || return capped
    # A case at the generation bound opened this route and would otherwise
    # have transmitted along it, so the run was cut off rather than reaching
    # extinction on its own — the same distinction `max_time` draws for a
    # route it censors.
    ind.generation >= max_generation && return true
    close_t = convert(
        T, _route_close(ind, close_keys[ri], removable[ri], interventions, route_applies[ri])
    )
    opening_id = _store_opening!(members, openings, members[j], ri, open_t, close_t)
    live && _watch_opening!(watch, j, live_route[ri])
    if live_route[ri]
        proj = route_projections[ri]
        proj === nothing || (full_snapshot[ri][j] = _remember(proj(ind)))
    end
    _propose_along!(
        route_targets, race, members[j], opening_id, open_t, close_t,
        traits, live_route[ri], ri
    )
    return capped
end

# What a route needs beyond proposing along its pairs. A route over existing
# members has nothing to create, opens on its window's `from` state, records
# the case with its infector and the route's name, and needs no built-in risk
# but an aborted infection, since the per-individual traits are already in its
# draws. A route that creates contacts as it goes (`_Offspring`) answers each
# of these differently.
_mint!(route_targets, race, ind, max_generation) = nothing
# A member over existing people (every model but a branching process's
# `_Tree`, which overrides this to give birth instead) is realised here if a
# lazily populated model had not needed it before now (see
# `EpiBranch.lazily_populate!`): every popped event, blocked or settled, asks
# for its member through this, so creating it here, rather than only once it
# is finally infected, is the latest point that still comes before anything
# mutates it.
_member!(members, race, k) = _realised!(race.state, members[k])
_case_contacts(contacts, rts, race, max_generation) = contacts
_route_open(route_targets, ind, w::RouteWindow) = window_open(ind, w)
_route_may_block(route_targets) = false
_route_builtin_blocks(route_targets) = _sellke_builtin_risk_blocks
# Take back a contact the race has just found was never made, for a route that
# lists the contacts it creates on their infector. A route over a fixed
# population records no contact for a blocked proposal and has nothing to
# take back.
_withdraw_contact!(route_targets, race, parent, contact) = nothing
function _record_infection!(route_targets, infector, ind, w, named)
    push!(infector.secondary_case_ids, ind.id)
    named && (ind.state[:infection_route] = w.name)
    return nothing
end

"""
    proposes_own_contacts(route) -> Bool

For route authors: whether `route` finds its own contacts for
[`propose_along`](@ref EpiBranch.propose_along), rather than listing them for
the race to walk as `(target_id, kernel)` pairs (an adjacency list, or
anything callable that way). `false` by default. Declare `true` for a route
whose contacts are cheaper to sample than to list, such as a spatial kernel
over a large population or contact with everyone in an area: mass action
(`MassAction`) declares it for exactly this reason. A route declaring `true`
must also implement [`propose_along`](@ref EpiBranch.propose_along) and
[`route_pair_kernel`](@ref EpiBranch.route_pair_kernel), and may implement
[`pending_beyond`](@ref EpiBranch.pending_beyond).
"""
proposes_own_contacts(route) = false

"""
    propose_along(route, infector_id, state, open_t, close_t, capped, traits) -> contacts

For route authors: the infections `route` proposes from `infector_id`'s
window on this route, open at `open_t`. `close_t` is the window's close, or
the run's time limit where the window has none and `capped` is `true`;
either way, the window is `[open_t, close_t)`, so propose only contacts
before `close_t`. Returns an iterable of
`(target_id, time)` pairs, each an absolute time at which that contact would
transmit if nothing blocked it.

Only asked of a route declaring [`proposes_own_contacts`](@ref
EpiBranch.proposes_own_contacts); every other route lists its targets instead
(a `RouteWindow`'s adjacency `reach`), and the race draws each pair's contact
time itself. The race does the rest: a target already settled, or the
infector itself, is dropped from what this returns, without `route` having to
check either; the per-individual `susceptibility` and `infectiousness` `route`
reads off `individuals(state)[...]` are not scaled again afterwards. `traits`
is whether any individual in the run departs from the defaults of each, which
`route` may use to skip the pair-by-pair lookup where neither does, as mass
action does; it is only ever a hint, since reading the records directly gives
the same answer.

With `capped` set, more contacts than this proposes may exist past `close_t`:
remember enough, on `route` itself, for [`pending_beyond`](@ref
EpiBranch.pending_beyond) to answer afterwards, so the race reports a run cut
off rather than one that reached extinction it cannot vouch for.
"""
function propose_along end

"""
    route_pair_kernel(route, infector_id, target_id, state) -> Union{Nothing, Distribution}

For route authors: the contact-interval kernel between `infector_id` and
`target_id` on this route. Only asked of a route declaring
[`proposes_own_contacts`](@ref EpiBranch.proposes_own_contacts), and only for
a pair whose proposed contact was blocked by a competing risk: the race draws
that pair's next contact from this kernel, conditioned on falling after the
blocked one, exactly as it would for a route that lists its targets. Return
`nothing` for a pair this route does not reach at all. Unlike
[`propose_along`](@ref EpiBranch.propose_along)'s proposals, the race scales
this kernel's draw by the pair's own `susceptibility` and `infectiousness`
itself, so return the unscaled kernel here.
"""
function route_pair_kernel end

"""
    pending_beyond(route, state, reinfects::Bool) -> Bool

For route authors: whether `route` left proposals beyond what
[`propose_along`](@ref EpiBranch.propose_along) has already made, because a
window with no natural close was sampled only up to the run's time limit
(`propose_along`'s `capped`). `false` by default, right for a route that
proposes every contact it draws. Asked once the race has otherwise run out of
candidates, so a route that samples for efficiency, as mass action does,
answers from what it recorded during `propose_along` and the final state,
rather than leaving the race to claim an extinction it cannot vouch for.

`reinfects` is whether the model's progression can ever bring a settled host
back as a target (see [`susceptible_again_time`](@ref)): a route with members
still reachable through it, though already infected, answers `true` when one
of them could still wane and `reinfects` holds.
"""
pending_beyond(route, state, reinfects::Bool) = false

"""
    resume_route!(route, race, ri, old_max_time, traits, proposer = route)

Resume a cut race (`simulate`'s continuation method): redraw, from
`old_max_time`, whatever `route` sampled only up to the previous call's
`max_time` because a window with no natural close left it capped (the `capped`
argument of [`propose_along`](@ref EpiBranch.propose_along); see
[`pending_beyond`](@ref EpiBranch.pending_beyond)).

The default is a no-op, which suits a route that lists its targets and never
caps a window. Redrawn contacts are submitted through `proposer`
(`propose_along(proposer, ...)`). A wrapper around `route` that needs to see
them, such as a tracing wrapper recording what the race considers, passes
itself as `proposer` so that the redraw does not bypass it. A route that
overrides this must also declare it with
[`resumable_route`](@ref EpiBranch.resumable_route).

A wrapper around a route, such as a structure outside the package might write
to see the contacts the race considers, defines both methods to hand the call
to the route it wraps. It passes `race` and the other arguments on unread, and
`proposer = wrapper` so that the redraw goes through the wrapper. A route of
your own supports a resumed run only by wrapping a built-in route that does,
such as [`MassAction`](@ref EpiBranch.MassAction). `race` is internal, so do not
read its fields.
"""
resume_route!(route, race, ri, old_max_time, traits, proposer = route) = nothing

"""
    resumable_route(route) -> Bool

Whether `route` has a `resume_route!` method of
its own. If it does, a race the route leaves with a pending window
([`pending_beyond`](@ref EpiBranch.pending_beyond)) is redrawn on resume
instead of being silently dropped by the no-op default. Defaults to `false`; a
route that declares [`proposes_own_contacts`](@ref EpiBranch.proposes_own_contacts)
and a non-default `pending_beyond` overrides both. A wrapper forwards it to the
route it wraps, together with [`resume_route!`](@ref EpiBranch.resume_route!).
"""
resumable_route(route) = false

# Whether a route left contacts past the time limit that it never proposed, so
# that a race which ran out of candidates was cut off rather than extinct. A
# route that proposes every contact it draws leaves none. Dispatches to the
# public `pending_beyond` for a route that proposes its own contacts.
function _pending_beyond(route_targets, race)
    proposes_own_contacts(route_targets) || return false
    return pending_beyond(route_targets, race.state, race.reinfects)
end

# Trace the contacts in `fresh` from their infector. They were drawn after the infector settled.
function _trace_contacts_of!(state, interventions, pos, route, infector_id, fresh)
    recorded = _recorded_contacts(route)
    recorded === nothing && return nothing
    any(traces_contacts, interventions) || return nothing
    drawn = collect(fresh)
    isempty(drawn) && return nothing
    infector = individuals(state)[infector_id]
    moved = typeof(infector)[]
    _walk_ring!(
        state, infector, interventions,
        (id, st) -> id == infector_id ? drawn : recorded(id, st), pos, moved
    )
    while !isempty(moved)
        _walk_ring!(state, popfirst!(moved), interventions, recorded, pos, moved)
    end
    return nothing
end

# Propose the infections one case's window on one route leads to. The default
# asks the route for every susceptible target and its pair kernel, and draws one
# contact per pair, keeping those inside the window. A route that finds its own
# contacts (`proposes_own_contacts`), such as mass action (`MassAction`),
# answers through the public `propose_along` instead: it returns the
# `(target_id, time)` pairs themselves, and the race does the submitting and
# the processed/reinfects bookkeeping that every other route gets through
# `_propose!` below.
function _propose_along!(
        route_targets::R, race, infector_id, opening_id, open_t, close_t, traits, live, ri,
        retrace = false
    ) where {R}
    if proposes_own_contacts(route_targets)
        live && throw(
            ArgumentError(
                "a route that proposes its own contacts reads no host records, " *
                    "so none can be watched"
            )
        )
        window = close_t - open_t
        capped = !isfinite(window) && isfinite(race.max_time)
        capped && (close_t = nextfloat(race.max_time))
        proposed = _propose_own(
            route_targets, infector_id, race.state, open_t, close_t, capped, traits,
            retrace || race.reinfects || close_t > race.max_time
        )
        retrace && _trace_contacts_of!(
            race.state, race.interventions, race.pos, route_targets, infector_id, proposed
        )
        for (target_id, t) in proposed
            _propose_contact!(race, target_id, infector_id, opening_id, t)
        end
        return nothing
    end
    (;
        state, rng, pos, processed, watch, snapshot, watched_keys,
        route_projections, full_snapshot, reinfects,
    ) = race
    infector = individuals(state)[infector_id]
    proj = route_projections[ri]
    for (target_id, kernel) in route_targets(infector_id, state)
        k = get(pos, target_id, 0)
        # A settled target still draws a proposal when the progression allows
        # reinfection: `HostImmunity`, on the pop, blocks it until the target's
        # immunity has waned.
        (k == 0 || (processed[k] && !reinfects)) && continue
        # Neither branch below needs the target's record unless something
        # reads it: `live` reads its watched keys, `traits` its
        # susceptibility. Leaving both out on a plain race leaves a merely
        # proposed target unrealised on a lazily populated model (see
        # `EpiBranch.lazily_populate!`), so a run costs in proportion to the
        # contacts the outbreak actually proposes rather than to every
        # susceptible node. `_realised!` is a single pointer comparison once a
        # target has been realised, so asking it again below costs nothing
        # extra when both need it.
        if live
            # This opening's draws come from the target's record as it
            # stands now, which is what later comparisons start from.
            target = _realised!(state, target_id)
            _watch_target!(watch, opening_id, k)
            _refresh_host!(snapshot, watched_keys, target, k)
            proj === nothing || (full_snapshot[ri][k] = _remember(proj(target)))
        end
        # Both per-individual traits are rate multipliers on this
        # pair's contact interval, folded into the draw rather than
        # resolved contact by contact.
        pair_rng = stream(rng, (infector_id, target_id), (:contact, ri))
        m = traits ?
            infector.infectiousness * _realised!(state, target_id).susceptibility : 1.0
        cand = _contact_time(
            rng, race.max_time, pair_rng, kernel, m, open_t, close_t, infector_id,
            target_id, race.best[k]
        )
        cand < close_t || continue
        _propose!(race, k, opening_id, cand)
    end
    return nothing
end

# A contact with a member who is the infector is wasted, as it would be under
# any route. A settled member is wasted too, unless the progression allows
# reinfection (`race.reinfects`; see `HostImmunity`), in which case the
# proposal is still recorded and held back until their immunity has waned.
# Shared by every route that proposes a target by id rather than listing it
# for the race to walk: a route that finds its own contacts (`propose_along`)
# and a model written against `contacts_of` alike.
function _propose_contact!(race, id, infector_id, opening_id, t)
    id == infector_id && return nothing
    k = race.pos[id]
    race.processed[k] && !race.reinfects && return nothing
    return _propose!(race, k, opening_id, t)
end

# Record a proposal through the race's own queues.
_propose!(race, k, opening_id, t) = _propose_member!(race.members, race, k, opening_id, t)

function _propose_member!(members, race, k, opening_id, t)
    return _propose!(
        race.queue, race.proposals, race.head, race.best, race.represents,
        k, opening_id, _time_value(t), race.may_block
    )
end

"""
    sellke_race!(state, members, rng, sim_opts; kwargs...) -> state

Run the Sellke/Dijkstra continuous-time competing-risks race over the individuals
`members` (global ids) and return `state`. `seed!(best, members, rng)` fills the candidate infection
times `best` (indexed `1:length(members)`) with exogenous introductions or a seed.
`targets(infective_id, state)` yields `(target_id, kernel)` for the contacts an
infective can reach, each with its pairwise contact-interval kernel. Members are
processed in increasing infection time (each pop is final); on processing, the
case's natural history is stamped and it exposes still-susceptible targets with a
`from`-timed contact interval accepted inside its infectious window. Each case's
`interventions` are resolved after its natural history, and any that remove it
from transmission (isolation, quarantine on being traced) shorten that window.

Each proposed infection is then put to the composed competing risks — the
model's own `risks` (what [`transmission_risks`](@ref) reports) and the
interventions — and declined if any of them blocks it. The pair goes on meeting:
a declined contact is followed by a further draw on the same edge, so blocking a
fraction of a pair's contacts thins that pair's hazard by the same fraction.
Per-individual susceptibility and infectiousness reach the same thinning through
the contact-interval draw, which turns a pair's survival `S(t)` into `S(t)^m`,
so they are not resolved here. A block that is certain and does not fade —
a constant `block_probability` of 1 past its `event_time`, neither given as
a `Distribution` or function that could read differently later — answers every
later proposal on the pair the same way, so the race stops proposing for it
instead of redrawing towards a foregone block, unless `recorder` ([`records_contacts`](@ref
EpiBranch.records_contacts)) says the pair's draws still matter; the pair
remains in each other's contacts for tracing and ring construction either
way, which read that relationship rather than the proposals.

A model with several transmission routes passes `routes`, a collection of
`(RouteWindow, targets)` pairs, in place of `from`/`until`/`targets`. Each route
opens and closes on its own window, and the interventions'
removals and removal risks such as isolation can cut any of them;
[`risk_applies`](@ref) decides which interventions reach each one by
its `name`, so a measure can close one route and leave another open. A case
infected along one of these routes has the route's `name` in its
`:infection_route`, which `linelist` reports. The single-window shorthand has
no named route and writes nothing.

`watches` names the host records each route's kernel reads, one tuple of
`individual.state` keys per route in route order, as
[`watched_records`](@ref EpiBranch.watched_records) reports them. A route that
watches nothing draws from hazards fixed for the run and its contacts are never
redrawn; `nothing`, the default, is a model with no such kernel at all.

`projections` names each route's projection in the same order, as
[`kernel_projection`](@ref EpiBranch.kernel_projection) reports it, or
`nothing` for a route with no live kernel. A route with a projection is
tracked even when it watches nothing: after a case's interventions resolve,
the race re-projects every host a pending or future draw still reads and
compares the result against what it read last, throwing when it has changed
without any of the route's declared `watches` moving — the declaration is
checked rather than trusted. `nothing`, the default, is a model with no such
kernel at all.

`introduction`, when given, is the `(kernel, until)` of the community hazard the
model seeded its members from: the contact-interval distribution of an
introduction from outside the population, and the time the introduction window
closes. The kernel can also differ between people, as a vector indexed by
host id or a function of the host id, each giving a rate or a distribution,
as an [`IntroductionHazard`](@ref)'s `rate` takes them. It says that a seeded time is a community
introduction rather than an index case, so the risks that act on the person are resolved against it — a
vaccinated person is protected from the community as from a neighbour — and a
blocked introduction is followed by the next one from the same hazard. The risks
of isolation and quarantine are not: they
stand in for removing an infector, and the source of an introduction is outside
the population. Omit `introduction` for a model whose seeds are index cases, which
are put to no risk at all. `arrivals`, a vector of days, are introduced cases:
each infects a member chosen at random from those not yet infected on its day.
`seeded`, the ids of chosen initial cases, are
seeded as index cases even when `introduction` is given: infected at the seed
whatever the risks, and recorded with `:seeded` set rather than as
introductions. A model that gives `introduction` and also seeds chosen initial
cases must pass them as `seeded`: left out, they are recorded as community
introductions and put to the risks. The `:infection_route` is `:external` for a community
introduction and `:arrival` for an arrival.

A `progression` whose transitions can reach `:susceptible_again` (see
[`susceptible_again_time`](@ref)) lets a settled member become a target once
more: every proposal still pending for them, from a household-mate still
infectious or a repeated community introduction, is held back by
[`HostImmunity`](@ref EpiBranch.HostImmunity) exactly as a blocked contact is,
and goes through once their immunity has waned. The earlier infection is kept
on [`Individual.episodes`](@ref Individual) via [`close_episode!`](@ref). A
progression that never sets `susceptible_again_time` costs nothing extra: no
settled member is ever offered again.

`max_time` ends the race at that time: individuals whose infection would fall
later are left uninfected, and the state is exactly the state of the full
run restricted to infections up to `max_time`. The exception is a mass-action route
(`MassAction`) whose infectious window never closes, which samples its contacts
only up to `max_time`: there the cut run is a draw of the same process rather
than the same draw. Returns `true` when the race ran
until no candidate infection remained (the population reached extinction) and
`false` when it was cut off at `max_time` with candidates still pending.

`max_generation` drops a settled case's own proposals once its generation
reaches it, leaving every case beyond that depth undrawn; everything at or
within the bound still runs to its own extinction or `max_time`.
`stopping_rules` is polled with [`should_stop`](@ref) once a case settles, for
whatever a caller's `max_time`/`max_generation` do not already cover (see
[`honoured_without_should_stop`](@ref EpiBranch.honoured_without_should_stop));
the race ends there too, also returning `false`.

`contacts(infective_id, state)` yields the ids of everyone that case was in
contact with, whether or not transmission followed, which is what contact
tracing acts on; it is therefore usually wider than `targets`, which yields only
those still susceptible. Omit it when the model has no interventions that trace.
A model whose contacts can come about later than the case's infection, such as
at a funeral, yields `(id, time)` pairs instead, where `time` is when that
person became a contact (`-Inf` for a standing relationship); it reaches the
interventions as `trace_contacts!`'s `not_before`. A model that passes `routes`
builds `contacts` with [`route_contacts`](@ref EpiBranch.route_contacts), which applies
the `traceable` and `contacts_from` of each route; a hand-written `contacts` ignores both.

The contact-interval `kernel` must be a **non-negative** distribution: the
"each pop is final" invariant relies on a candidate time `open_t + dt` never
preceding the infector's own window-open (`dt ≥ 0`). A kernel with support on
the negatives would break the shortest-path race with no error.

`max_time`, `max_generation` and `stopping_rules` are resolved from `sim_opts`
rather than passed. Once the race ends, the aggregate bookkeeping of `state`
(`cumulative_cases`, `max_infection_time`, `extinct`) is reconciled from the
per-individual state the race wrote directly, so a model with its own
simulation loop need not do so. The remaining keywords are `seed!`, `targets`
or `routes`, `from`, `until`, `interventions`, `contacts`, `risks`,
`introduction`, `arrivals`, `introduced`, `seeded`, `watches`, `projections`,
`recorder`. `introduced` is the [`IntroducedCases`](@ref) of the model. Without it, a
continued race draws no further arrivals.
"""
function sellke_race!(
        state::SimulationState, members::AbstractVector{Int},
        rng::AbstractRNG, sim_opts::SimOpts; kwargs...
    )
    extinct = _sellke_race!(
        state, members, rng; max_time = _max_time(sim_opts),
        max_generation = _max_generation(sim_opts),
        stopping_rules = _poll_rules(sim_opts), kwargs...
    )
    return _reconcile_sellke_bookkeeping!(state, extinct)
end

# Keep a record to compare against later. A projection may hand back a mutable
# history that an intervention appends to in place, which would then compare
# equal to itself and hide the change, so anything that is not plain bits is
# copied. The usual named tuple of numbers is bits and is kept as it stands.
_remember(record) = isbits(record) ? record : deepcopy(record)

# A member's value of one watched key. An absent key reads as `_ABSENT`, which
# no state value can equal, so a key an intervention writes for the first time
# counts as a move.
_watched_value(ind::Individual, key::Symbol) = get(ind.state, key, _ABSENT)

# Nothing is watched when no kernel declares a record, so there is no snapshot.
_refresh_host!(::Nothing, watched_keys, ind::Individual, k) = nothing
function _refresh_host!(snapshot, watched_keys, ind::Individual, k)
    for (ki, key) in enumerate(watched_keys)
        snapshot[ki, k] = _remember(_watched_value(ind, key))
    end
    return nothing
end

# A race with fixed kernels has no host records to watch. Dispatching on
# absent declarations keeps the unused watch buffers and snapshots out of setup.
function _race_watch(state, members, rts, ::Nothing, ::Nothing)
    return (;
        watch = nothing, snapshot = nothing, watched_keys = (), key_routes = (),
        route_projections = map(_ -> nothing, rts), full_snapshot = nothing,
        live_route = map(_ -> false, rts), live = false,
    )
end

function _race_watch(state, members, rts, watches, projections)
    m = length(members)
    route_keys = _route_watch_keys(watches, length(rts))
    watched_keys = _watched_union(route_keys)
    # A route with a live projection is tracked even when it watches nothing:
    # declaring no key is a claim that nothing can move its hazard, and the
    # race holds the kernel to that claim (`_check_undeclared_read!`) rather
    # than drawing from it unchecked.
    route_projections = _route_projections(projections, length(rts))
    live_route = Bool[
        !isempty(route_keys[ri]) || route_projections[ri] !== nothing
            for ri in eachindex(route_keys)
    ]
    live = any(live_route)
    key_routes = [
        [ri for ri in eachindex(route_keys) if key in route_keys[ri]]
            for key in watched_keys
    ]
    # What each watched key held on each member when contacts were last drawn
    # from it. A key can change type as well as value (a date that was absent
    # until a dose), so the store takes anything. A live kernel needs every
    # member's starting record, so a lazily populated model (see
    # `EpiBranch.lazily_populate!`) realises its whole population here rather
    # than only the people the outbreak reaches: watching a record and
    # creating people as the outbreak needs them do not mix.
    snapshot = live ?
        Any[
            _remember(_watched_value(_realised!(state, id), key))
            for key in watched_keys, id in members
        ] : Matrix{Any}(undef, 0, 0)
    # The full record each route's projection read last from a host with a
    # pending or future draw, kept only for a route that has one.
    full_snapshot = [
        proj === nothing ? Any[] : Any[nothing for _ in 1:m] for proj in route_projections
    ]

    watch = _LiveWatch(live ? m : 0, length(rts))
    return (;
        watch, snapshot, watched_keys, key_routes, route_projections,
        full_snapshot, live_route, live,
    )
end

# The keys each route's kernel declares. A model gives one tuple per route, in
# route order; `nothing` is a model with no live kernel at all.
function _route_watch_keys(watches, nroutes::Int)
    watches === nothing && return [() for _ in 1:nroutes]
    keys = [Tuple(w) for w in watches]
    length(keys) == nroutes || throw(
        ArgumentError(
            "`watches` must name the watched records of each of the $nroutes " *
                "routes (got $(length(keys)))"
        )
    )
    for ks in keys
        all(k -> k isa Symbol, ks) || throw(
            ArgumentError("`watches` must name `individual.state` keys as `Symbol`s")
        )
    end
    return keys
end

function _watched_union(route_keys)
    declared = Symbol[]
    for ks in route_keys, key in ks
        key in declared || push!(declared, key)
    end
    return declared
end

# The projection each route's kernel reads through, one per route in route
# order, or `nothing` for a route with no live kernel. Mirrors
# `_route_watch_keys`, since the race checks a kernel's `watches` against what
# its own projection actually reads.
function _route_projections(projections, nroutes::Int)
    projections === nothing && return fill(nothing, nroutes)
    projs = collect(projections)
    length(projs) == nroutes || throw(
        ArgumentError(
            "`projections` must name the projection of each of the $nroutes " *
                "routes (got $(length(projs)))"
        )
    )
    return projs
end

# The hosts whose records a pending or future draw of a live kernel reads: the
# infectors of openings still open and the unsettled members those openings
# reach. Only these are compared after a case settles, each once however many
# openings read it, so the check costs what is in play rather than the whole
# population.
struct _LiveWatch
    open::Vector{Int}              # openings still open
    source::Vector{Int}            # each opening's infector, by position
    reach::Vector{Vector{Int}}     # the members each opening reached when drawn
    as_infector::Vector{Int}       # open openings each member is the infector of
    as_target::Vector{Int}         # open openings that reached each member
    tracked::Vector{Int}           # members any open opening reads
    slot::Vector{Int}              # each member's place in `tracked`, or 0
    opened_by::Vector{Vector{Int}} # the openings each member made
    reached_by::Vector{Vector{Int}} # the openings that reached each member
    # Members whose records moved at this case, per route: a route hears only
    # about the keys its own kernel declared.
    moved::Vector{Vector{Int}}
end
# The seeds' opening has no infector and a fixed kernel, so it is never watched.
function _LiveWatch(m::Int, nroutes::Int)
    return _LiveWatch(
        Int[], [0], [Int[]], zeros(Int, m), zeros(Int, m), Int[], zeros(Int, m),
        [Int[] for _ in 1:m], [Int[] for _ in 1:m], [Int[] for _ in 1:nroutes]
    )
end

function _track!(w::_LiveWatch, k)
    w.slot[k] == 0 || return nothing
    push!(w.tracked, k)
    w.slot[k] = length(w.tracked)
    return nothing
end

function _untrack_at!(w::_LiveWatch, idx)
    k = w.tracked[idx]
    moved = pop!(w.tracked)
    if idx <= length(w.tracked)
        w.tracked[idx] = moved
        w.slot[moved] = idx
    end
    w.slot[k] = 0
    return nothing
end

# Every opening takes a slot, so an opening's position in `openings` is its
# position here. A route neither watching a key nor holding a projection
# takes its slot and no more: its contacts are never redrawn and nothing of
# its hosts is read.
# Absent watch declarations have no opening records to retain.
_watch_opening!(::Nothing, infector, watched::Bool) = nothing
function _watch_opening!(w::_LiveWatch, infector, watched::Bool)
    push!(w.source, infector)
    push!(w.reach, Int[])
    watched || return nothing
    push!(w.open, length(w.reach))
    push!(w.opened_by[infector], length(w.reach))
    w.as_infector[infector] += 1
    return _track!(w, infector)
end

function _watch_target!(w::_LiveWatch, opening, k)
    push!(w.reach[opening], k)
    push!(w.reached_by[k], opening)
    w.as_target[k] += 1
    return _track!(w, k)
end

# Whether a host record that a pending or future draw reads has moved since
# contacts were last drawn from it, updating the remembered records as it goes
# and listing the members that moved in `w.moved`.
# The settled case's own record is brought up to date without counting as a
# move: contacts to it are settled, and its own contacts are drawn after this
# check.
function _records_changed!(
        snapshot, watched_keys, key_routes, state, members, case, now,
        w::_LiveWatch, openings, processed,
        full_snapshot = nothing, route_projections = nothing, route_names = nothing
    )
    # `case == 0` is a deferred action's own event, which settles nobody: it
    # has no position of its own to pre-stamp against its own writes, and the
    # scan below, over every tracked host, already covers whomever it wrote to.
    case == 0 || _refresh_host!(snapshot, watched_keys, individuals(state)[members[case]], case)
    kept = 0
    for oi in w.open
        if openings[oi].close_t >= now
            kept += 1
            w.open[kept] = oi
        else
            w.as_infector[w.source[oi]] -= 1
            for k in w.reach[oi]
                w.as_target[k] -= 1
            end
            empty!(w.reach[oi])
        end
    end
    resize!(w.open, kept)
    for list in w.moved
        empty!(list)
    end
    idx = 1
    any_moved = false
    while idx <= length(w.tracked)
        k = w.tracked[idx]
        if w.as_infector[k] == 0 && (processed[k] || w.as_target[k] == 0)
            _untrack_at!(w, idx)
            continue
        end
        ind = individuals(state)[members[k]]
        # The routes this host's own moved keys already explain, so the
        # undeclared-read check below compares only a route none of them
        # cover.
        host_moved = Int[]
        for (ki, key) in enumerate(watched_keys)
            current = _watched_value(ind, key)
            isequal(snapshot[ki, k], current) && continue
            snapshot[ki, k] = _remember(current)
            any_moved = true
            # The member's keys are compared together, so a route it is already
            # listed for is listed once however many of its keys moved.
            for ri in key_routes[ki]
                list = w.moved[ri]
                (isempty(list) || last(list) != k) && push!(list, k)
                ri in host_moved || push!(host_moved, ri)
            end
        end
        _check_undeclared_read!(
            full_snapshot, route_projections, route_names, w, openings,
            ind, k, now, processed, host_moved
        )
        idx += 1
    end
    return any_moved
end

# The live routes currently reading `k`'s record: those of an open opening it
# is the infector of, and, while it has not settled, those of an open opening
# that reached it. A route not in this list has nothing of its projection to
# compare here.
function _live_routes(w::_LiveWatch, openings, k, now, processed)
    routes = Int[]
    for oi in w.opened_by[k]
        openings[oi].close_t >= now || continue
        openings[oi].route in routes || push!(routes, openings[oi].route)
    end
    if !processed[k]
        for oi in w.reached_by[k]
            openings[oi].close_t >= now || continue
            openings[oi].route in routes || push!(routes, openings[oi].route)
        end
    end
    return routes
end

# A kernel's `watches` is a claim that nothing else its projection reads can
# move. Re-project every live route still reading `k` and compare against
# what it read last; a route whose own declared keys (`host_moved`) already
# cover `k` is skipped, since it redraws regardless, but a mismatch on any
# other route means the claim was false, and the race throws naming it rather
# than drawing from a hazard that went stale unnoticed.
function _check_undeclared_read!(
        full_snapshot, route_projections, route_names, w::_LiveWatch, openings,
        ind, k, now, processed, host_moved
    )
    route_projections === nothing && return nothing
    for ri in _live_routes(w, openings, k, now, processed)
        proj = route_projections[ri]
        proj === nothing && continue
        # Resynced on every pass, whether this route redraws `k` or not, so a
        # later pass compares against what the route last read rather than
        # what it read when it first drew from this host.
        current = _remember(proj(ind))
        previous = full_snapshot[ri][k]
        full_snapshot[ri][k] = current
        (ri in host_moved || isequal(previous, current)) && continue
        on_route = route_names === nothing ? "" : " on route :$(route_names[ri])"
        throw(
            ArgumentError(
                "a PairKernel$on_route reads a record that changed although " *
                    "none of its declared `watches` did; declare the key it reads"
            )
        )
    end
    return nothing
end

_link(p::_Pending, chain) = _Pending(p.opening, chain, p.time, p.queued)

# The largest member position popped at the current clock since opening `oi`
# was made. The number of openings only grows, so the pops since then are the
# last ones in `pops`.
function _passed_since(pops, passed, oi)
    isempty(pops) && return 0
    first(pops[1]) >= oi && return passed
    since = 0
    for k in length(pops):-1:1
        made, position = pops[k]
        made < oi && break
        since = max(since, position)
    end
    return since
end

# A pair's contact interval under its kernel scaled by the multiplier `m`, given
# that it exceeds `after`; infinite when no mass lies beyond.
function _draw_beyond(rng::AbstractRNG, kernel, m::Real, after)
    ls = logccdf(kernel, after)
    isfinite(ls) || return oftype(float(after), Inf)
    return _draw_below(rng, kernel, m, ls)
end

# A record that moved changes only the pairs it enters: those of an open opening
# whose infector moved, and those reaching a moved member that has not settled,
# or that has but can still be reinfected (see `reinfects` in `_propose_along!`).
# Their contacts are drawn again from the hazards now in force, conditioned on
# the exposure already elapsed, and every other proposal stands, external
# introductions included. A pair with no pending proposal is drawn again too:
# its earlier draw may have fallen past the window, which a new record can
# change. Fixed kernels never take this path. Returns how many proposals it
# unlinked.
function _redraw_moved!(
        queue, proposals, head, best, represents, w::_LiveWatch,
        openings, processed, pos, rts, state, now, pops, passed, rng, reinfects
    )
    # Opening => the members whose pairs with it are drawn again, or `nothing`
    # for all of them.
    redo = Dict{Int, Union{Nothing, Set{Int}}}()
    for (ri, moved) in enumerate(w.moved)
        for k in moved
            for oi in w.opened_by[k]
                openings[oi].route == ri || continue
                openings[oi].close_t >= now && (redo[oi] = nothing)
            end
            processed[k] && !reinfects && continue
            for oi in w.reached_by[k]
                openings[oi].route == ri || continue
                openings[oi].close_t >= now || continue
                members_hit = get!(Set{Int}, redo, oi)
                members_hit === nothing || push!(members_hit, k)
            end
        end
    end
    redoes(oi, j) = haskey(redo, oi) && (redo[oi] === nothing || j in redo[oi])
    hit = Set{Int}()
    for (oi, members_hit) in redo
        for j in (members_hit === nothing ? w.reach[oi] : members_hit)
            (processed[j] && !reinfects) || push!(hit, j)
        end
    end
    # Unlink the proposals drawn again, keeping the rest in order.
    unlinked = 0
    for j in hit
        q = head[j]
        head[j] = 0
        last = 0
        while q != 0
            proposal = proposals[q]
            next_q = proposal.chain
            if !redoes(proposal.opening, j)
                last == 0 ? (head[j] = q) : (proposals[last] = _link(proposals[last], q))
                last = q
            else
                unlinked += 1
            end
            q = next_q
        end
        last == 0 || (proposals[last] = _link(proposals[last], 0))
        best[j] = oftype(best[j], Inf)
        represents[j] = 0
    end
    # A record change at this clock governs contacts at this clock too, so a
    # pair is drawn again given no contact strictly before `now`, and a contact
    # due at `now` under the new hazard, an atom there, stays due. That holds
    # only for pairs the race has not yet resolved at this clock: a pair whose
    # member sits at or below a position popped at `now` since its opening was
    # made has had its contact at `now` resolved, and is drawn given no contact
    # up to and including `now`. Contact times are stored as `open_t + dt`, and the exposure recomputed as `now - open_t`
    # can be off by the clock's resolution, so the draw starts `slack` early and
    # is then carried past any contact whose stored time falls before `now`.
    slack = 2 * eps(float(now))
    # In opening order, so that what the race draws depends on the records that
    # moved and not on the order the bookkeeping happened to visit them in.
    for oi in sort!(collect(keys(redo)))
        members_hit = redo[oi]
        opening = openings[oi]
        source = individuals(state)[opening.infector]
        passed_since = _passed_since(pops, passed, oi)
        for (id, kernel) in _on_route((_, t) -> t(opening.infector, state), rts, opening.route)
            j = get(pos, id, 0)
            (j == 0 || (processed[j] && !reinfects)) && continue
            members_hit === nothing || j in members_hit || continue
            m = source.infectiousness * individuals(state)[id].susceptibility
            m <= 0 && continue
            pair_rng = stream(rng, (opening.infector, id), (:contact, opening.route))
            lower = now - opening.open_t - slack
            dt = lower <= 0 ? _traits_scaled_draw(pair_rng, kernel, m) :
                _draw_beyond(pair_rng, kernel, m, lower)
            # The next contact after one in the past is the same hazard
            # conditioned on falling later. The draw is therefore exact given
            # no contact before `now`, or none up to it once `now` is resolved.
            resolved = j <= passed_since
            while opening.open_t + dt < now || (resolved && opening.open_t + dt == now)
                dt = _draw_beyond(pair_rng, kernel, m, dt)
            end
            candidate = opening.open_t + dt
            candidate < opening.close_t || continue
            _propose!(
                queue, proposals, head, best, represents, j, oi, candidate, true
            )
        end
    end
    # Each member's earliest proposal, kept or new, takes its place in the heap.
    for j in hit
        _requeue!(queue, proposals, head, best, represents, j)
    end
    return unlinked
end

# After the case at position `case` settled at `now` (0 for a deferred action's
# own event), redraw the pending contacts of any record that moved, and
# compact the proposals once enough of them are orphaned. Returns the updated
# orphan count.
function _redraw_if_moved!(
        orphans, case, now, queue, proposals, head, best, represents,
        snapshot, watched_keys, key_routes, state, members, watch,
        openings, processed, full_snapshot, route_projections,
        route_names, pos, rts, pops, passed, rng, reinfects
    )
    _records_changed!(
        snapshot, watched_keys, key_routes, state, members,
        case, now, watch, openings, processed,
        full_snapshot, route_projections, route_names
    ) || return orphans
    orphans += _redraw_moved!(
        queue, proposals, head, best, represents,
        watch, openings, processed, pos, rts, state, now, pops, passed, rng,
        reinfects
    )
    if orphans > max(length(members), length(proposals) ÷ 2)
        _compact_proposals!(queue, proposals, head, best, represents, processed, reinfects)
        orphans = 0
    end
    return orphans
end

# Rebuild `proposals` and the heap from the proposals still linked to members
# that have not settled, dropping those a redraw unlinked and those to members
# already settled. Each member keeps its proposals in order, and only its
# earliest goes back in the heap: an entry for any other is skipped when popped,
# and a blocked contact requeues the next earliest. A settled member's chain is
# kept too when `reinfects`, since a proposal to them held back by
# `HostImmunity` is still due once they wane, not abandoned.
#
# A deferred action owns an event (`member == 0`) that names no proposal
# this walk knows how to rebuild. It is saved here and put straight back
# once the queue holds everything else again; left alone, `empty!(queue)`
# below would drop it on the floor with its `effect!` never run.
function _compact_proposals!(queue, proposals, head, best, represents, processed, reinfects = false)
    deferred = eltype(queue.heap)[]
    _each_event(e -> e.member == 0 && push!(deferred, e), queue)
    kept = empty(proposals)
    empty!(queue)
    for j in eachindex(head)
        q = head[j]
        head[j] = 0
        representative = 0
        last = 0
        while (reinfects || !processed[j]) && q != 0
            proposal = proposals[q]
            push!(kept, _Pending(proposal.opening, 0, proposal.time, false))
            id = length(kept)
            last == 0 ? (head[j] = id) : (kept[last] = _link(kept[last], id))
            q == represents[j] && (representative = id)
            last = id
            q = proposal.chain
        end
        represents[j] = representative
        if representative != 0
            kept[representative] = _queue(kept[representative])
            _enqueue!(queue, _Event(best[j], j, representative))
        end
    end
    copy!(proposals, kept)
    foreach(e -> _enqueue!(queue, e), deferred)
    return nothing
end
