# ── Mass action on the race ──────────────────────────────────────────
#
# Under mass action every infectious case meets every other member of a closed
# population, each pair at a constant rate set by the two members' mixing
# groups, so a pair's contact interval is exponential at that rate. That is a
# clique of the race, and it runs there unchanged, but asking a route for every
# pair costs a draw per pair on every opening: O(N) per case. Only the pairs
# whose first contact falls inside the infector's window lead to a proposal, and
# with an exponential interval each pair does so independently, with probability
# `1 - exp(-r·L)` over a window of length `L`, so a mass-action route samples
# just those pairs, by geometric skips through each group, and draws each one's
# contact time from the exponential conditioned on falling inside the window.
# That is the same process as drawing every pair and discarding the late ones,
# at a cost per contact rather than per pair.
#
# Per-individual traits give each pair its own rate, the group's rate scaled by
# the infector's infectiousness and the member's susceptibility. The route then
# samples at a bound on those rates, the group's largest susceptibility, and keeps
# each selected pair with the ratio of its own contact probability to the
# bound's, which leaves exactly the pairs with a contact at their own rate, still
# at a cost per contact.
#
# Everything else is the race's: blocked contacts redraw on the pair (the pair
# kernel below), interventions and risks resolve when a proposal is popped, and
# the infector of a case is the member whose contact reached it first.

"""
    MassAction(state, members; mixing_by = (), rate, calendar = nothing, from, keep = nothing)

Mass-action contacts among `members` (global ids) of `state`, as the `targets`
of a `_sellke_race!` route.

A member's mixing group is the tuple of its `mixing_by` attribute values, read
off its state when the route is built (`missing` for any it lacks), so with
`mixing_by = ()` everyone shares the group `()`. `rate(infector_group,
target_group)` is the contact rate from one infective in the first group to
one member of the second: `β/N` for homogeneous mixing, or `M[b, a]/n[b]` for a
contact matrix `M[b, a]` giving the rate at which one infective in band `a`
contacts the `n[b]` members of band `b` between them. The rate may be any real type,
a dual under automatic differentiation included, and is fixed for the run.

`calendar`, a [`Steps`](@ref) or [`Seasonal`](@ref) schedule or a callable
`t -> multiplier`, scales every pair's rate by the schedule's value on the
calendar day, exactly as a [`PairKernel`](@ref)'s `calendar` does. `from`
names the state each member's window opens at (`:infection` unless the model
gives it a later one), read back when a blocked pair's next contact needs the
calendar day its window opened on. A `calendar` with a declared
[`EpiBranch.calendar_bound`](@ref) (`Steps` and `Seasonal` both have one)
folds into the bound described below, keeping the cost per contact; a plain
callable has none, so with it in force every pair in a group is drawn
directly, at O(N) per case, the cost an unbounded window already incurs.

`keep`, a function `(infector, target, time) -> share` of the two
[`Individual`](@ref)s and the calendar day, thins the proposed contacts: each is kept
with the share returned, a number from 0 to 1, with `rate` as the bound on the rate of
a pair. It applies where the route already thins by susceptibility, and to a contact
redrawn after a block.

Each group's largest susceptibility is also read when the route is built, as the
bound its proposals are sampled at. A member's susceptibility may fall during the
run but not rise above that bound, which is how the race already reads it: as set
when the member is created. The route also records what it left past the run's
time limit, so build one for each run.
"""
struct MassAction{T <: Real, S <: Real, U <: Real, C, K}
    groups::Vector{Vector{Int}}  # member ids in each mixing group
    group_of::Dict{Int, Int}     # member id → index of its group
    rate::Matrix{T}              # rate[a, b]: one infective in a to one member of b
    max_susceptibility::Vector{S}  # largest susceptibility in each group
    # cut[a, b]: an unbounded window of an infective in a was sampled only up to
    # the run's time limit, while it could still reach b.
    cut::Matrix{Bool}
    # Reused across every `propose_along` call on this route, which otherwise
    # runs once per infectious window, since one race never calls it
    # concurrently with itself; reuse spares an allocation on each call.
    contacts::Vector{Tuple{Int, U}}
    calendar::C                  # `nothing`, or a schedule scaling every rate
    from::Symbol                 # the state each member's window opens at
    keep::K                      # `nothing`, or `(infector, target, time) -> share to keep`
end

function MassAction(groups, group_of, rate, max_susceptibility, cut, contacts, calendar, from)
    return MassAction(
        groups, group_of, rate, max_susceptibility, cut, contacts, calendar, from, nothing
    )
end

function MassAction(
        state::SimulationState, members; mixing_by::Tuple = (), rate,
        calendar = nothing, from::Symbol = :infection, keep = nothing
    )
    keys = Any[]
    index = Dict{Any, Int}()
    groups = Vector{Int}[]
    group_of = Dict{Int, Int}()
    for id in members
        record = individuals(state)[id].state
        key = Tuple(get(record, k, missing) for k in mixing_by)
        g = get!(index, key) do
            push!(keys, key)
            push!(groups, Int[])
            length(keys)
        end
        push!(groups[g], id)
        group_of[id] = g
    end
    rates = [rate(keys[a], keys[b]) for a in eachindex(keys), b in eachindex(keys)]
    all(r -> isfinite(r) && r >= 0, rates) || throw(
        ArgumentError("mass-action contact rates must be finite and non-negative")
    )
    promote_type(float(eltype(rates)), _timetype(state)) <: _timetype(state) || throw(
        ArgumentError(
            "a callable mass-action rate runs in Float64, but it returned $(eltype(rates)); " *
                "give the rate as a mixing value or `mixing_rate` to differentiate through it"
        )
    )
    max_susceptibility = [
        maximum(id -> individuals(state)[id].susceptibility, group) for group in groups
    ]
    return MassAction(
        groups, group_of, float.(rates), max_susceptibility,
        zeros(Bool, length(groups), length(groups)),
        Tuple{Int, _timetype(state)}[],
        calendar, from, keep
    )
end

# The route as any other: every susceptible member with its pair kernel. This
# is for anything that walks a route's targets; the race itself proposes
# through `propose_along` below and asks for single pairs through
# `route_pair_kernel`.
function (m::MassAction)(infector_id, state)
    a = m.group_of[infector_id]
    return (
        (id, Exponential(inv(m.rate[a, b])))
            for b in eachindex(m.groups) if m.rate[a, b] > 0
            for id in m.groups[b]
            if id != infector_id && !is_infected(individuals(state)[id])
    )
end

proposes_own_contacts(::MassAction) = true

function route_pair_kernel(m::MassAction, infector_id, target_id, state)
    r = m.rate[m.group_of[infector_id], m.group_of[target_id]]
    r > 0 || return nothing
    kernel = Exponential(inv(r))
    m.calendar === nothing && m.keep === nothing && return kernel
    # The race scales this kernel's redraw by elapsed time since the window
    # opened (see `_next_contact`), so the opening it needs is this infector's
    # own, recovered from `from` exactly as it was then.
    opening = _window_open(individuals(state)[infector_id], m.from)
    m.keep === nothing && return _CalendarScaledKernel(kernel, m.calendar, opening)
    people = individuals(state)
    schedule = _PairKeep(m.keep, m.calendar, people[infector_id], people[target_id])
    return _CalendarScaledKernel(kernel, schedule, opening)
end

# The share of a pair's contacts a `keep` function leaves, as a calendar schedule
# so that a redraw after a block thins as the first draw did. It multiplies the route's
# own calendar, if any.
struct _PairKeep{K, C, A, B}
    keep::K
    calendar::C
    infector::A
    target::B
end
calendar_shape(::_PairKeep) = SmoothCalendar()
function calendar_multiplier(s::_PairKeep, t::Real)
    scale = s.calendar === nothing ? 1.0 : calendar_multiplier(s.calendar, t)
    return scale * _keep_share(s.keep, s.infector, s.target, t)
end
function calendar_bound(s::_PairKeep)
    s.calendar === nothing && return 1.0
    bound = calendar_bound(s.calendar)
    return bound === nothing ? nothing : bound
end

function _keep_share(keep, infector, target, time)
    share = keep(infector, target, time)
    (share isa Real && 0 <= share <= 1) || throw(
        ArgumentError(
            "a mixing `keep` must return a share between 0 and 1, got $share for " *
                "persons $(infector.id) and $(target.id) on day $time"
        )
    )
    return Float64(share)
end

propose_along(m::MassAction, infector_id, state, open_t, close_t, capped, traits) =
    _propose_own(m, infector_id, state, open_t, close_t, capped, traits, true)

# The race calls this for a route that proposes its own contacts. `kept` says
# whether the window can be asked for again (it reaches past the time limit or
# is a redraw after a pause), and a stream is stored only then. Any other route
# just proposes.
_propose_own(route, infector_id, state, open_t, close_t, capped, traits, kept) =
    propose_along(route, infector_id, state, open_t, close_t, capped, traits)

function _propose_own(m::MassAction, infector_id, state, open_t, close_t, capped, traits, kept)
    infector = individuals(state)[infector_id]
    a = m.group_of[infector_id]
    window = close_t - open_t
    contacts = empty!(m.contacts)
    share = m.keep === nothing ? nothing :
        (id, t) -> _keep_share(m.keep, infector, individuals(state)[id], t)
    for (b, group) in enumerate(m.groups)
        r = traits ? m.rate[a, b] * infector.infectiousness : m.rate[a, b]
        bound = traits ? r * m.max_susceptibility[b] : r
        bound > 0 || continue
        # A window that never closes would have this case contact every
        # member. A contact after the run's time limit is never used, so with
        # one in force the window is sampled only up to it, and the route
        # remembers that contacts were left beyond it (`pending_beyond`). A
        # window that closes on its own is sampled whole, which keeps a run
        # cut at the time limit the same draw as the full run.
        capped && (m.cut[a, b] = true)
        window > 0 || continue
        key = (:mass_action, b)
        rng = kept || capped || isinf(close_t) ? stream(state.rng, infector_id, key) :
            unkept_stream(state.rng, infector_id, key)
        _sample_contacts!(
            contacts, state, group, r, bound, traits, open_t, window, m.calendar, rng;
            share
        )
    end
    return contacts
end

# A mass-action route that also keeps each case's drawn contacts as `(id,
# time)` pairs, for tracing and ring vaccination to read. It is built only
# when an intervention reads contacts; other runs keep nothing. A redraw on
# resume goes through `propose_along` here and adds to the kept contacts.
struct _RecordedContacts{M <: MassAction, U <: Real}
    route::M
    kept::Dict{Int, Vector{Tuple{Int, U}}}
end
function _RecordedContacts(m::MassAction{T, S, U}) where {T, S, U}
    return _RecordedContacts(m, Dict{Int, Vector{Tuple{Int, U}}}())
end

proposes_own_contacts(::_RecordedContacts) = true
route_pair_kernel(r::_RecordedContacts, infector_id, target_id, state) =
    route_pair_kernel(r.route, infector_id, target_id, state)
pending_beyond(r::_RecordedContacts, state, reinfects::Bool) =
    pending_beyond(r.route, state, reinfects)
resumable_route(r::_RecordedContacts) = resumable_route(r.route)
resume_route!(r::_RecordedContacts, race, ri, old_max_time, traits) =
    resume_route!(r.route, race, ri, old_max_time, traits, r)

function _propose_own(r::_RecordedContacts, infector_id, state, open_t, close_t, capped, traits, kept)
    contacts = _propose_own(r.route, infector_id, state, open_t, close_t, capped, traits, kept)
    append!(get!(r.kept, infector_id, valtype(r.kept)()), contacts)
    return contacts
end

# Source of a case's contacts for the race: nothing for a route that keeps none.
_recorded_contacts(::Any) = nothing
_recorded_contacts(r::_RecordedContacts) = (id, _) -> get(r.kept, id, ())

# Every pair in `group`, at rate `r` scaled by the member's susceptibility when
# `traits` is set, sampled by the pairs with a contact in the window. A
# `calendar` schedule with no `calendar_bound` (a plain function of time)
# cannot be bounded in advance, so with one in force every pair has a contact
# to try and each draws its time directly, at O(N) per case; the geometric-skip
# sampling below, which needs a bound on the rate, does not apply to it. An
# unbounded window with no calendar is drawn the same way, since every pair is
# certain to contact eventually.
#
# Otherwise pairs are selected at a `bound` rate (`bound` itself, or `bound`
# scaled by a `calendar`'s own bound where one is declared): the gap to the next
# pair with a contact is geometric with the envelope's per-pair probability
# `p`. A pair at its own, lower probability `pk` is kept with probability
# `pk/p`, and its time is drawn from its own hazard conditioned on `dt ≤
# window`. With no calendar that hazard is the plain exponential at `rate`;
# with a bounded calendar it is the pair's own `_CalendarScaledKernel`, so a
# `Steps` or `Seasonal` schedule keeps the per-contact cost a fixed rate
# allows.
#
# Under `CommonRandomNumbers` (`rng` is then not `state.rng`) a window with no
# calendar or a bounded one starts in time order, by
# `_sample_contacts_in_time_order!`, for the first `_TIME_ORDERED_SPAN /
# envelope`. Each member not yet contacted then draws its own contact time.
function _sample_contacts!(
        contacts, state, group, r, bound, traits, open_t, window, calendar, rng;
        share = nothing
    )
    pair_rate(id) = traits ? r * individuals(state)[id].susceptibility : r
    check_bound(rate) = rate <= bound || throw(
        ArgumentError(
            "a member's susceptibility rose above its group's largest when " *
                "the mass-action route was built; set it when the member is created"
        )
    )
    cal_bound = calendar === nothing ? nothing : calendar_bound(calendar)
    envelope = cal_bound === nothing ? bound : bound * cal_bound
    direct = calendar === nothing ? !isfinite(window) : cal_bound === nothing
    earlier = Set{Int}()
    start = length(contacts)
    if rng !== state.rng && (calendar === nothing || cal_bound !== nothing)
        head = min(window, oftype(window, _TIME_ORDERED_SPAN / envelope))
        contacted = _sample_contacts_in_time_order!(
            contacts, group, envelope, bound, traits ? pair_rate : nothing, check_bound,
            calendar, open_t, head, rng; share
        )
        head < window || return nothing
        earlier = contacted === nothing ?
            Set{Int}(contacts[i][1] for i in (start + 1):length(contacts)) : contacted
        direct = true
        open_t += head
        window -= head
    end
    if direct
        for id in group
            rate = pair_rate(id)
            rate > 0 || continue
            dt = calendar === nothing ? randexp(rng) / rate :
                rand(rng, _CalendarScaledKernel(Exponential(inv(rate)), calendar, open_t))
            id in earlier || !isfinite(dt) || dt > window ||
                _push_kept!(contacts, id, open_t, dt, window, rate, calendar, rng, share)
        end
        return nothing
    end
    p = -expm1(-envelope * window)
    logq = log1p(-p)
    n = length(group)
    i = 0
    while true
        gap = log1p(-rand(rng)) / logq
        gap < n - i || break
        i += 1 + floor(Int, gap)
        id = group[i]
        if cal_bound === nothing
            rate, pk = bound, p
            if traits
                rate = pair_rate(id)
                check_bound(rate)
                pk = -expm1(-rate * window)
                rand(rng) * p < pk || continue
            end
            dt = -log1p(-rand(rng) * pk) / rate
        else
            rate = traits ? pair_rate(id) : r
            traits && check_bound(rate)
            rate > 0 || continue
            kernel = _CalendarScaledKernel(Exponential(inv(rate)), calendar, open_t)
            pk = -expm1(-cumhazard(kernel, window))
            rand(rng) * p < pk || continue
            dt = _time_at_log_survival(kernel, log1p(-rand(rng) * pk))
        end
        _push_kept!(contacts, id, open_t, dt, window, rate, calendar, rng, share)
    end
    return nothing
end

# A pair's first candidate contact, `dt` after `open_t`, as a contact. With a `share`
# function it is kept with that share; a candidate not kept is followed by the
# pair's next candidate, drawn from its own rate, until one is kept or the window ends.
function _push_kept!(contacts, id, open_t, dt, window, rate, calendar, rng, ::Nothing)
    push!(contacts, (id, open_t + dt))
    return nothing
end
function _push_kept!(contacts, id, open_t, dt, window, rate, calendar, rng, share)
    while rand(rng) >= share(id, open_t + dt)
        elapsed = dt
        dt += calendar === nothing ? randexp(rng) / rate :
            rand(rng, _CalendarScaledKernel(Exponential(inv(rate)), calendar, open_t + elapsed))
        (isfinite(dt) && dt <= window) || return nothing
    end
    push!(contacts, (id, open_t + dt))
    return nothing
end

# The expected number of contacts per member, at the bounding rate, up to which
# a window is sampled in time order.
const _TIME_ORDERED_SPAN = 1.0

# One case's contacts with a group as the events of a Poisson process over the
# whole group, in time order, thinned against the calendar. The draws do not
# depend on the window; a shorter window keeps the first of the same
# contacts. A pair's first kept event is its contact. Returns the set of
# members contacted, where it kept one, or `nothing`.
function _sample_contacts_in_time_order!(
        contacts, group, envelope, bound, pair_rate, check_bound, calendar, open_t,
        window, rng; share = nothing
    )
    n = length(group)
    total = n * envelope
    first_new = length(contacts) + 1
    contacted = nothing
    elapsed = zero(window)
    while true
        elapsed += randexp(rng) / total
        id = group[rand(rng, 1:n)]
        u = rand(rng)
        elapsed <= window || break
        if pair_rate !== nothing || calendar !== nothing || share !== nothing
            rate = pair_rate === nothing ? bound : pair_rate(id)
            pair_rate === nothing || check_bound(rate)
            scale = calendar === nothing ? one(rate) :
                calendar_multiplier(calendar, open_t + elapsed)
            share === nothing || (scale *= share(id, open_t + elapsed))
            u * envelope < rate * scale || continue
        end
        if contacted === nothing
            any(i -> contacts[i][1] == id, first_new:length(contacts)) && continue
        else
            id in contacted && continue
            push!(contacted, id)
        end
        push!(contacts, (id, open_t + elapsed))
        if contacted === nothing && length(contacts) - first_new >= 32
            contacted = Set{Int}(contacts[i][1] for i in first_new:length(contacts))
        end
    end
    return contacted
end

# Redraw the group pairs `propose_along` left capped (`m.cut`) from
# `old_max_time` over the extended window: each still-infectious member with
# an opening on this route whose window never closes (`close_t == Inf`) gets
# one fresh call to `propose_along`, over `[old_max_time, Inf)`, exactly as
# though their window had just opened there. The contact interval is
# exponential and so memoryless: this redraw therefore gives the same draw
# as sampling the whole window at once would have given; a member whose
# window did close before the race stopped was never capped and needs no
# redraw.
# Only one redraw per infector: several resumes can each leave their own
# now-superseded opening recorded for the same member, and resampling for
# each would draw that member's remaining contacts more than once.
resumable_route(::MassAction) = true
function resume_route!(m::MassAction, race, ri, old_max_time, traits, proposer = m)
    any(m.cut) || return nothing
    (; buffers, members) = race
    T = typeof(old_max_time)
    seen = Set{Int}()
    for idx in 1:length(buffers.openings)
        opening = buffers.openings[idx]
        (opening.route == ri && isinf(opening.close_t)) || continue
        infector_id = opening.infector
        (infector_id == 0 || infector_id in seen) && continue
        push!(seen, infector_id)
        opening_id = _store_opening!(
            members, buffers.openings, infector_id, ri, old_max_time, T(Inf)
        )
        _propose_along!(
            proposer, race, infector_id, opening_id, old_max_time, T(Inf), traits, false, ri,
            true
        )
    end
    return nothing
end

# Whether a window sampled only up to the time limit could still have reached a
# member left uninfected, in which case the run was cut off rather than extinct.
function pending_beyond(m::MassAction, state, reinfects::Bool)
    any(m.cut) || return false
    return any(CartesianIndices(m.cut)) do ab
        a, b = Tuple(ab)
        m.cut[a, b] && any(m.groups[b]) do id
            ind = individuals(state)[id]
            (!is_infected(ind) || (reinfects && isfinite(susceptible_again_time(ind)))) &&
                ind.susceptibility > 0
        end
    end
end
