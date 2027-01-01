# ── Mixing beside a network ──────────────────────────────────────────
#
# A `NetworkProcess` given `mixing` transmits on two routes at once: its listed
# contacts, and every other pair of people. The second is the first over the
# complement of the adjacency, so the simulation and the likelihood run it as a
# `RoutedNetwork` of those two routes (`_routed_view`). A `BackgroundHazard` has
# no source, so it is not a route: the race draws it on a daily clock (see
# `_background_tick!` in sellke.jl).

"""
    BackgroundHazard(rate; summary = nothing)

A hazard of infection on each person that does not depend on who is infectious,
for the `background` of a [`NetworkProcess`](@ref). `rate(person, day,
summary)` returns the rate per day for a person (an [`Individual`](@ref)) on a
calendar day, and can differ between people and over time.

The rate is read at the start of each day, for every uninfected person, and held
for that day. `summary(state, day)` is called once at the same moment, and its
value is the third argument of `rate`: a way to make the rate depend on the run
so far without scanning it once per person. With no `summary` the third argument
is `nothing`. A person's susceptibility multiplies the rate, and interventions
protect against it as they do against a listed contact.

Infections it causes have `:infection_route = :background`. A run with a
background hazard needs a finite `max_time`, because it never runs out of people
to infect while any are left. The likelihood functions do not read it.

```julia
# a rate of 0.001 per day for each earlier infection in the person's town
summary = (state, day) -> Dict(
    g => count(p -> is_infected(p) && p.state[:town] == g, individuals(state)) for g in 1:2)
BackgroundHazard((person, day, counts) -> 0.001 * counts[person.state[:town]]; summary)
```
"""
struct BackgroundHazard{R, S}
    rate::R
    summary::S
end

function BackgroundHazard(rate; summary = nothing)
    (rate isa Function || !isempty(methods(rate))) || throw(
        ArgumentError(
            "a BackgroundHazard `rate` must be a function `(person, day, summary) -> rate`"
        )
    )
    summary === nothing || summary isa Function || !isempty(methods(summary)) || throw(
        ArgumentError("a BackgroundHazard `summary` must be a function `(state, day) -> value`")
    )
    return BackgroundHazard(rate, summary)
end

Base.show(io::IO, ::BackgroundHazard) = print(io, "BackgroundHazard(...)")

_background_summary(h::BackgroundHazard, state, day) =
    h.summary === nothing ? nothing : h.summary(state, day)

# The rate a person is exposed to on `day`, with their susceptibility applied.
function _background_rate(h::BackgroundHazard, ind, day, summary)
    r = h.rate(ind, day, summary)
    (r isa Real && isfinite(r) && r >= 0) || throw(
        ArgumentError(
            "a BackgroundHazard rate must be finite and non-negative, got $r for " *
                "person $(ind.id) on day $day"
        )
    )
    return Float64(r) * Float64(ind.susceptibility)
end

_validate_mixing(::Nothing, adjacency) = nothing
function _validate_mixing(kernel::AbstractVector, adjacency)
    throw(
        ArgumentError(
            "`mixing` cannot be a per-contact vector, since its pairs are not listed; " *
                "give a distribution, a function of the pair or a PairKernel"
        )
    )
end
function _validate_mixing(kernel, adjacency)
    kernel isa Union{Distribution, Function, PairKernel} || throw(
        ArgumentError(
            "`mixing` must be a distribution, a function of the pair or a PairKernel, " *
                "got $(typeof(kernel))"
        )
    )
    return _validate_kernel(kernel, adjacency; route = :mixing)
end

_has_mixing(m::NetworkProcess) = m.mixing !== nothing

# Everyone outside a person's listed contacts, other than themselves, built on
# each access.
struct _ComplementAdjacency{A} <: AbstractVector{Vector{Int}}
    adjacency::A
end
Base.size(c::_ComplementAdjacency) = size(c.adjacency)
function Base.getindex(c::_ComplementAdjacency, i::Int)
    n = length(c.adjacency)
    outside = trues(n)
    outside[i] = false
    for nb in _contacts(c.adjacency, i)
        outside[nb] = false
    end
    return findall(outside)
end

# The network and its mixing as the two routes of a `RoutedNetwork`. Tracing
# reaches listed contacts only, so the mixing route is not traceable.
function _routed_view(m::NetworkProcess)
    network = RouteWindow(:network, m.window, m.edge_kernel, m.adjacency, :infection, 1.0)
    mixing = RouteWindow(
        :mixing, m.window, m.mixing, _ComplementAdjacency(m.adjacency), :infection, 0.0
    )
    return RoutedNetwork(
        [network, mixing]; introductions = m.introductions, n = length(m.adjacency)
    )
end

# ── Likelihood ───────────────────────────────────────────────────────
#
# Data from a model with mixing has a contact list for each of its two routes,
# so it is a `RoutedInfections`, read and evaluated as for the `RoutedNetwork`
# of the two routes. The lists are built in full, a list of everyone else for each
# person, so the data takes memory in proportion to the population squared.

function _routed_spec(model::ModelSpec{<:NetworkProcess})
    return ModelSpec(
        _routed_view(model.process), model.progression, model.interventions,
        model.attributes, model.observation, model.recorder, model.case_definition
    )
end

# The data of a model with mixing, read as for its routed view.
function _mixing_infections(state, model, community_end, followup_end, host_times)
    isempty(host_times) || throw(
        ArgumentError("`host_times` is not available for a NetworkProcess with mixing")
    )
    return infections(state, _routed_spec(model); community_end, followup_end)
end

function _refuse_background(model::NetworkProcess)
    model.background === nothing || throw(
        ArgumentError(
            "the likelihood does not read a BackgroundHazard: its rate depends on " *
                "the run so far, which the infection times alone do not give"
        )
    )
    return nothing
end

function Distributions.loglikelihood(
        data::RoutedInfections, model::NetworkProcess; kwargs...
    )
    _refuse_background(model)
    _has_mixing(model) || throw(
        ArgumentError("routed infection data needs a NetworkProcess with `mixing`")
    )
    return loglikelihood(data, _routed_view(model); kwargs...)
end

function Distributions.loglikelihood(
        data::RoutedInfections, model::ModelSpec{<:NetworkProcess}; kwargs...
    )
    _refuse_background(model.process)
    _has_mixing(model.process) || throw(
        ArgumentError("routed infection data needs a NetworkProcess with `mixing`")
    )
    return loglikelihood(data, _routed_spec(model); kwargs...)
end
