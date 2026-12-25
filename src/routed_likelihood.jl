# ── Pairwise survival likelihood over several routes ─────────────────
#
# Each susceptible faces the sum of the hazards of every route from every
# infector that can reach it. Survival sums the cumulative hazard of each route,
# and the event term at an infection time is a log-sum-exp over every route and
# infector.

"""
    RoutedInfections(route_names, contacts, infectious_time, removal_time,
                            infection_time, is_index; community_end = Inf,
                            followup_end = Inf, host_times = (;), seeded = nothing)

Outbreak data over several transmission routes for the pairwise likelihood: an infection record
per person, with a separate infectious window and contact list for each
route, in the order `route_names` gives. `contacts[r][i]` lists the people `i`
can infect on route `r`, as the `reach` of [`RouteWindow`](@ref); `infectious_time[r]`
and `removal_time[r]` are when route `r` opened and closed for each person,
the same windows the simulation used. The remaining arguments are as for
[`InfectionLayer`](@ref): `infection_time`, `is_index`,
`community_end`, `followup_end` and `host_times` are shared across routes because
they describe the person. `seeded`, a mask like
`is_index`, marks chosen initial cases, which the likelihood conditions on even
when a community hazard explains every other infection.
"""
struct RoutedInfections{
        T <: Real, H <: NamedTuple, N <: AbstractVector,
        C <: AbstractVector{<:AbstractVector{<:AbstractVector}},
        VF <: AbstractVector{<:AbstractVector}, VR <: AbstractVector{<:AbstractVector},
        VT <: AbstractVector, VB <: AbstractVector, VS <: AbstractVector,
    } <: InfectionLayer
    route_names::N
    contacts::C
    infectious_time::VF
    removal_time::VR
    infection_time::VT
    is_index::VB
    community_end::T
    followup_end::T
    host_times::H
    seeded::VS
end

function RoutedInfections(
        route_names::AbstractVector{Symbol},
        contacts::AbstractVector{<:AbstractVector{<:AbstractVector{<:Integer}}},
        infectious_time::AbstractVector{<:AbstractVector{<:Real}},
        removal_time::AbstractVector{<:AbstractVector{<:Real}},
        infection_time::AbstractVector{<:Real}, is_index::AbstractVector{Bool};
        community_end = Inf, followup_end = Inf, host_times = (;), seeded = nothing
    )
    n_routes = length(route_names)
    (
        length(contacts) == n_routes && length(infectious_time) == n_routes &&
            length(removal_time) == n_routes
    ) || throw(
        ArgumentError(
            "route_names, contacts, infectious_time and removal_time must each " *
                "have one entry per route"
        )
    )
    n = length(infection_time)
    seeded === nothing || length(seeded) == n || throw(
        ArgumentError("infection_time and seeded must cover the same hosts")
    )
    length(is_index) == n || throw(
        ArgumentError("infection_time and is_index must cover the same hosts")
    )
    for r in 1:n_routes
        (
            length(contacts[r]) == n && length(infectious_time[r]) == n &&
                length(removal_time[r]) == n
        ) || throw(
            ArgumentError(
                "route :$(route_names[r]) must cover the same $n hosts as infection_time"
            )
        )
        for (i, nb) in enumerate(contacts[r]), j in nb
            1 <= j <= n || throw(
                ArgumentError(
                    "route :$(route_names[r]) host $i lists contact $j, outside the " *
                        "$n hosts in the structure"
                )
            )
        end
    end
    host_times isa NamedTuple ||
        throw(ArgumentError("host_times must be a named tuple of per-host vectors"))
    all(length(v) == n for v in values(host_times)) || throw(
        ArgumentError("host_times columns must cover the same $n hosts as infection_time")
    )

    T = promote_type(
        eltype(infection_time), typeof(community_end), typeof(followup_end), Float64,
        (eltype(v) for v in infectious_time)..., (eltype(v) for v in removal_time)...
    )
    adj = [Vector{Int}[Int.(nb) for nb in route] for route in contacts]
    return RoutedInfections(
        Vector{Symbol}(route_names), adj,
        [Vector{T}(v) for v in infectious_time], [Vector{T}(v) for v in removal_time],
        Vector{T}(infection_time), Vector{Bool}(is_index),
        T(community_end), T(followup_end), host_times,
        seeded === nothing ? zeros(Bool, n) : Vector{Bool}(seeded)
    )
end

Base.length(d::RoutedInfections) = length(d.infection_time)

seeded_hosts(d::RoutedInfections) = d.seeded

function contact_structure(data::RoutedInfections)
    throw(
        ArgumentError(
            "RoutedInfections has a separate contact structure per route; " *
                "evaluate it with `pairwise_surv_loglik(windows, data)` or " *
                "a structure's own `loglikelihood` rather than " *
                "`compile_contact_pairs`"
        )
    )
end

function prepare_community_hazard(::MassActionHazard, ::RoutedInfections)
    throw(
        ArgumentError(
            "MassActionHazard reads a single infectious window per person, but " *
                "RoutedInfections carries a separate one per route; wrap it in " *
                "RoutedMassActionHazard(route, hazard), naming the route whose windows " *
                "it should read"
        )
    )
end

"""
    RoutedMassActionHazard(route, hazard::MassActionHazard)

Mass action confined to one route of a [`RoutedInfections`](@ref):
`hazard`'s `I(t)` is read off the infectious windows of the route named
`route`. Pass it as [`pairwise_surv_loglik`](@ref)'s `external_hazard`; a bare
[`MassActionHazard`](@ref) is rejected for `RoutedInfections`.
"""
struct RoutedMassActionHazard{T <: Real}
    route::Symbol
    hazard::MassActionHazard{T}
end

_valid_external(::RoutedMassActionHazard) = true
_population_hazard(::RoutedMassActionHazard) = true
community_hazard_active(m::RoutedMassActionHazard) = community_hazard_active(m.hazard)
_ext_explains_index(m::RoutedMassActionHazard) = _ext_explains_index(m.hazard)

prepare_community_hazard(m::RoutedMassActionHazard) = prepare_community_hazard(m.hazard)

function _routed_mass_action_index(data::RoutedInfections, route::Symbol)
    r = findfirst(==(route), data.route_names)
    r === nothing && throw(
        ArgumentError(
            "RoutedMassActionHazard names route :$route, not among data's routes " *
                "$(data.route_names)"
        )
    )
    return r
end

function prepare_community_hazard(m::RoutedMassActionHazard, data::RoutedInfections)
    r = _routed_mass_action_index(data, m.route)
    _schedule_is_exact(data, nothing) ||
        _refuse_mass_action(m.hazard, "an isolation that ends or leaks")
    return mass_action_schedule(
        m.hazard, data.infectious_time[r], data.removal_time[r]
    )
end

# ── Evaluation ───────────────────────────────────────────────────────
#
# Several routes share the compiled layout and per-susceptible loop of a single
# route. Each row of the layout names its route, and these methods give the
# window, kernel and removal handling of that route.

@inline _open_time(data::RoutedInfections, ρ, i) = data.infectious_time[ρ][i]
@inline _close_time(data::RoutedInfections, ρ, i) = data.removal_time[ρ][i]
_covered_hosts(data::RoutedInfections) = length(data.infection_time)
_time_eltype(data::RoutedInfections) = eltype(data.infection_time)
_component_structure(data::RoutedInfections) = _merged_structure(data.contacts)

function compile_contact_pairs(
        data::RoutedInfections; external_hazard = 0.0,
        condition_on::ConditionOn = RecruitedIndex()
    )
    infected = .!isnan.(data.infection_time)
    return _compile_route_pairs(
        data.contacts, condition_mask(condition_on, data), infected,
        external_hazard, seeded_hosts(data)
    )
end

# The kernel of each route and whether interventions end it, in the order of
# the routes of `data`; it replaces the single kernel of the one-route likelihood.
struct _RouteKernels{K}
    kernels::K
    gated::Vector{Bool}
end

function _route_kernels(windows, data::RoutedInfections)
    n_routes = length(data.contacts)
    length(windows) == n_routes || throw(
        ArgumentError(
            "windows must have one entry per route ($n_routes), got $(length(windows))"
        )
    )
    Symbol[w.name for w in windows] == data.route_names || throw(
        ArgumentError("windows must be given in the same order as data's routes")
    )
    return _RouteKernels(
        [w.kernel for w in windows], Bool[removed_by_interventions(w) for w in windows]
    )
end

# A route that interventions do not end keeps exposing its susceptibles through a
# stretch they removed the infector for on another route.
_route_gaps(k::_RouteKernels, ρ, gaps) = k.gated[ρ] ? gaps : nothing

_pair_kernel(k::_RouteKernels, layout::ContactPairsLayout, r, data) =
    _pair_kernel(k.kernels[layout.route[r]], layout, r, data)

# The parameter type over every route: a shared distribution gives it directly,
# any other kernel is probed on the first row of its route.
function _kernel_partype(k::_RouteKernels, layout, data, ::Type{T}) where {T}
    S = Union{}
    probed = falses(length(k.kernels))
    for (ρ, kernel) in enumerate(k.kernels)
        kernel isa ContinuousUnivariateDistribution || continue
        S = promote_type(S, Distributions.partype(kernel))
        probed[ρ] = true
    end
    for r in eachindex(layout.is_ext)
        layout.is_ext[r] && continue
        ρ = layout.route[r]
        probed[ρ] && continue
        S = promote_type(S, Distributions.partype(_pair_kernel(k, layout, r, data)))
        probed[ρ] = true
    end
    return promote_type(T, S)
end

function pairwise_reduce(
        reduction::PairwiseReduction, windows::AbstractVector{<:RouteWindow},
        data::RoutedInfections, layout::ContactPairsLayout;
        external_hazard = 0.0, susceptibility = nothing
    )
    all(<=(length(windows)), layout.route) || throw(
        ArgumentError("the layout has a route beyond the $(length(windows)) windows given")
    )
    return pairwise_reduce(
        reduction, _route_kernels(windows, data), data, layout;
        external_hazard, susceptibility
    )
end

"""
    pairwise_surv_loglik(windows, data::RoutedInfections; external_hazard = 0.0,
                         susceptibility = nothing) -> Real

Log-likelihood of an outbreak over several routes under `windows`, a collection of
[`RouteWindow`](@ref)s in the same order as `data`'s routes, giving the
kernel and ending states of each route. Interventions end every route.

The survival of each susceptible is the sum of the cumulative hazards of every
route from every possible infector on it (routes are independent competing
risks). The event term of an infected person is the log of the summed hazard,
over every route and every possible infector, at their infection time: the
marginal density of whichever route and infector draw came first in the race. A route that is not removed by interventions
keeps exposing its susceptibles through a stretch that an intervention such as
`Isolation` or `Quarantine` removed the infector for on another route; one
that is removed by them has that stretch, read from `data`'s `host_times` as the
single-route likelihood reads it, taken out of its own exposure.

`external_hazard` is community infection shared across every route, as for
the single-route likelihood. A bare [`MassActionHazard`](@ref) is
rejected here, because it has no single infectious window to read when `data`
has one per route; pass a [`RoutedMassActionHazard`](@ref) naming the
route whose windows it should read instead.

`susceptibility` is an effect on people's own risk of infection, such as a
candidate [`VaccineEffect`](@ref) or a model's interventions, exactly as for
the single-route likelihood: through
[`susceptibility_components`](@ref EpiBranch.susceptibility_components) the
effect says how it scales every hazard a person faces, from every route and
the external hazard alike, and a susceptible it modifies contributes the
weighted mixture of their escape and infection under each component of the
effect. A susceptible it leaves unmodified keeps the plain sum above.

# Example

```julia
using EpiBranch, Distributions
household = [[2, 3], [1, 3], [1, 2], Int[]]
community = [[4], Int[], Int[], [1]]
windows = [
    RouteWindow(:household; until = (:recovered,),
        kernel = Exponential(4.0), reach = household),
    RouteWindow(:community; until = (:recovered,), kernel = Exponential(20.0),
        reach = community),
]
data = RoutedInfections(
    [:household, :community], [household, community],
    [[0.0, 0.0, 0.0, NaN], [0.0, 0.0, 0.0, NaN]],
    [[6.0, 6.0, 6.0, NaN], [6.0, 6.0, 6.0, NaN]],
    [0.0, 2.0, 3.0, NaN], [true, false, false, false]
)
pairwise_surv_loglik(windows, data)
```
"""
function pairwise_surv_loglik(
        windows::AbstractVector{<:RouteWindow}, data::RoutedInfections;
        external_hazard = 0.0, susceptibility = nothing
    )
    layout = compile_contact_pairs(data; external_hazard)
    return pairwise_surv_loglik(windows, data, layout; external_hazard, susceptibility)
end
