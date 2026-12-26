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
