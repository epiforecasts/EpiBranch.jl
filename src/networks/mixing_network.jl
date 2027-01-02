# ── Mixing and a background hazard beside a network ──────────────────
#
# A `NetworkProcess` given `mixing` transmits on two routes at once: its listed
# contacts, and mass action among everyone (`MassAction`), so the simulation runs
# as a `RoutedNetwork` of those two routes (`_routed_view`). The mass-action route
# samples its contacts per contact rather than per pair, and is not traceable. A
# `BackgroundHazard` has no source, so it is not a route: the race draws its
# proposals itself (see `_background_event!` in sellke.jl).

"""
    NetworkMixing(; mixing_by = (), rate, keep = nothing)

Mass-action transmission among everyone, for the `mixing` of a
[`NetworkProcess`](@ref). As for a [`MixingProcess`](@ref), a person's mixing group
is the tuple of their `mixing_by` attributes, and `rate(infector_group,
target_group)` is the rate at which one infective in the first group contacts one
person in the second.

`keep`, a function `(infector, target, time) -> share` of the two
[`Individual`](@ref)s and the calendar day, returns the share of the contacts
proposed at `rate` to keep, a number from 0 to 1. `rate` is then the bound on the rate
of a pair, and `keep` lets the rate depend on both people and the time. With no
`keep` every contact is kept.

```julia
# Travel between towns: contacts across towns are kept on the days of a weekend only
NetworkMixing(; mixing_by = (:town,), rate = (a, b) -> a == b ? 0.0 : 1.0e-5,
    keep = (infector, target, day) -> mod(day, 7) >= 5 ? 1.0 : 0.0)
```
"""
struct NetworkMixing{R, K}
    mixing_by::Tuple
    rate::R
    keep::K
end

function NetworkMixing(; mixing_by::Tuple = (), rate, keep = nothing)
    (rate isa Function || !isempty(methods(rate))) || throw(
        ArgumentError("the `rate` of a NetworkMixing must be a function `(a, b) -> rate`")
    )
    keep === nothing || keep isa Function || !isempty(methods(keep)) || throw(
        ArgumentError(
            "the `keep` of a NetworkMixing must be a function " *
                "`(infector, target, time) -> share`"
        )
    )
    return NetworkMixing(mixing_by, rate, keep)
end

Base.show(io::IO, ::NetworkMixing) = print(io, "NetworkMixing(...)")

# The route is built with the run, because its groups are read from the people.
proposes_own_contacts(::NetworkMixing) = true

_has_mixing(m::NetworkProcess) = m.mixing !== nothing

# The mass-action route of a run: everyone is created, to read the groups.
_built_reach(reach, w, state) = reach
function _built_reach(reach::NetworkMixing, w, state::SimulationState)
    n = length(individuals(state))
    for id in 1:n
        _realised!(state, id)
    end
    return MassAction(
        state, 1:n; reach.mixing_by, reach.rate, reach.keep, from = w.window.from
    )
end

# The network and its mixing as the two routes of a `RoutedNetwork`. Tracing
# reaches listed contacts only, so the mixing route is not traceable.
function _routed_view(m::NetworkProcess)
    network = RouteWindow(:network, m.window, m.edge_kernel, m.adjacency, :infection, 1.0)
    mixing = RouteWindow(:mixing, m.window, nothing, m.mixing, :infection, 0.0)
    return RoutedNetwork(
        [network, mixing]; introductions = m.introductions, n = length(m.adjacency)
    )
end

"""
    BackgroundHazard(keep; rate, summary = nothing)

A hazard of infection on each person that does not depend on who is infectious,
for the `background` of a [`NetworkProcess`](@ref). It proposes infections at the
bound `rate` per person per day, for a person drawn at random, and keeps each with
the share `keep(person, day, summary)` returns, a number from 0 to 1, for a person (an
[`Individual`](@ref)) on a calendar day. A person's rate is then `rate` times that
share, which can differ between people and over time, and no person is read other than
the one drawn.

`summary(state, day)`, read on the first proposal of each day that reaches an
uninfected person, gives the third argument of `keep`: a way to make the rate depend on
the run so far. With no `summary` the third argument is `nothing`. A person's
susceptibility multiplies the share, so the product must not exceed 1.

Infections it causes have `:infection_route = :background`, and interventions protect
against it as they do against a contact. A run with a background hazard needs a finite
`max_time`, because it never runs out of people to infect while any are left. The
likelihood functions do not read it.

```julia
# a rate of up to 0.001 per day, 0.0001 for each earlier infection in the person's town
summary = (state, day) -> Dict(
    g => count(p -> is_infected(p) && p.state[:town] == g, individuals(state)) for g in 1:2)
BackgroundHazard((person, day, counts) -> 0.1 * min(counts[person.state[:town]], 10);
    rate = 1.0e-3, summary)
```
"""
struct BackgroundHazard{K, S}
    keep::K
    rate::Float64
    summary::S
end

function BackgroundHazard(keep; rate::Real, summary = nothing)
    (keep isa Function || !isempty(methods(keep))) || throw(
        ArgumentError(
            "a BackgroundHazard `keep` must be a function `(person, day, summary) -> share`"
        )
    )
    summary === nothing || summary isa Function || !isempty(methods(summary)) || throw(
        ArgumentError("a BackgroundHazard `summary` must be a function `(state, day) -> value`")
    )
    (isfinite(rate) && rate > 0) || throw(
        ArgumentError("the `rate` of a BackgroundHazard must be finite and positive, got $rate")
    )
    return BackgroundHazard(keep, Float64(rate), summary)
end

Base.show(io::IO, ::BackgroundHazard) = print(io, "BackgroundHazard(...)")

_background_summary(h::BackgroundHazard, state, day) =
    h.summary === nothing ? nothing : h.summary(state, day)

# The share of the proposals kept for a person on `day`, with susceptibility applied.
function _background_share(h::BackgroundHazard, ind, day, summary)
    share = h.keep(ind, day, summary)
    (share isa Real && 0 <= share) || throw(
        ArgumentError(
            "a BackgroundHazard `keep` must return a share from 0 to 1, got $share for " *
                "person $(ind.id) on day $day"
        )
    )
    share = Float64(share) * Float64(ind.susceptibility)
    share <= 1 || throw(
        ArgumentError(
            "the rate of a BackgroundHazard for person $(ind.id) on day $day is " *
                "above its `rate` bound: the share kept, times susceptibility, is $share"
        )
    )
    return share
end

function _refuse_unread(model::NetworkProcess)
    (model.mixing === nothing && model.background === nothing) || throw(
        ArgumentError(
            "the likelihood does not read `mixing` or a BackgroundHazard of a " *
                "NetworkProcess: their hazards are not listed contacts, and a " *
                "BackgroundHazard depends on the run so far, which the infection times " *
                "alone do not give"
        )
    )
    return nothing
end
