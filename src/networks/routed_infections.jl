# ── Reading a routed network outbreak back ───────────────────────────

const RoutedNetworkInfections = RoutedInfections

"""
    routed_network_infections(state, model::ModelSpec{<:RoutedNetwork};
                              community_end = _community_end(model.process), followup_end = Inf)
        -> RoutedInfections
    routed_network_infections(state, process::RoutedNetwork) -> RoutedInfections

Collect the infection times of a routed-network outbreak simulated from
`model`, with the infectious window of each route and any lapsing removal read
back as the simulation closed them.
"""
function routed_network_infections(
        state::SimulationState,
        model::ModelSpec{<:RoutedNetwork}; community_end = _community_end(model.process),
        followup_end = Inf
    )
    process = model.process
    n = process.n
    length(individuals(state)) == n || throw(
        ArgumentError(
            "the state has $(length(individuals(state))) individuals but the routed " *
                "network has $n nodes"
        )
    )
    derived = something(process.from, infectious_from(model.progression))
    windows = [_start_unset(w, derived) for w in process.windows]
    n_routes = length(windows)

    infection_time = fill(NaN, n)
    is_index = falses(n)
    infectious_time = [fill(NaN, n) for _ in 1:n_routes]
    removal_time = [fill(Inf, n) for _ in 1:n_routes]
    for (k, ind) in enumerate(individuals(state))
        get(ind.state, :infected, false) || continue
        infection_time[k] = ind.infection_time
        is_index[k] = get(ind.state, :index, false)
        for (r, w) in enumerate(windows)
            infectious_time[r][k] = window_open(ind, w)
            removal_time[r][k] = window_close(ind, w, model.interventions)
        end
    end

    for w in windows
        proposes_own_contacts(w.reach) && throw(
            ArgumentError(
                "route :$(w.name) proposes its own contacts, which the routed-network " *
                    "likelihood does not yet read back into a fixed adjacency list"
            )
        )
    end
    contacts = [Vector{Int}[Int.(nb) for nb in w.reach] for w in windows]
    route_names = Symbol[w.name for w in windows]
    host_times = layer_host_times(state, model, ())
    return RoutedInfections(
        route_names, contacts, infectious_time, removal_time,
        infection_time, is_index; community_end, followup_end, host_times,
        seeded = seeded_column(state)
    )
end

function routed_network_infections(state::SimulationState, process::RoutedNetwork; kwargs...)
    return routed_network_infections(state, ModelSpec(process); kwargs...)
end

"""
    loglikelihood(data::RoutedNetworkInfections, model::RoutedNetwork;
                  condition_on = RecruitedIndex(), susceptibility = nothing,
                  layout = nothing) -> Real
    loglikelihood(data::RoutedNetworkInfections, model::ModelSpec{<:RoutedNetwork};
                  condition_on = RecruitedIndex(), layout = nothing) -> Real

Log-likelihood of routed-network outbreak data under the route windows and
community hazard of `model`, conditioning on index cases according to `condition_on`:
`pairwise_surv_loglik(model.windows, data, layout; external_hazard,
susceptibility)`, with the rate of the model's [`IntroductionHazard`](@ref) as
`external_hazard`. For a `ModelSpec`, every intervention must declare [`infection_likelihood_compatible`](@ref) and `susceptibility` is the
interventions of the model. `layout`, as for the household likelihood, is a layout
built once with [`compile_contact_pairs`](@ref) and the `external_hazard` of the
model; `condition_on` is then ignored. An intervention of a `ModelSpec` is refused
if its [`risk_applies`](@ref EpiBranch.risk_applies) differs between the routes of
the model. Any intervention wrapped in [`OnRoutes`](@ref) is refused as well, even
one naming every route.
"""
function Distributions.loglikelihood(
        data::RoutedNetworkInfections, model::RoutedNetwork;
        condition_on::ConditionOn = RecruitedIndex(), susceptibility = nothing,
        layout::Union{Nothing, ContactPairsLayout} = nothing
    )
    if layout === nothing
        layout = compile_contact_pairs(
            data; external_hazard = _external_hazard(model), condition_on
        )
    end
    return pairwise_surv_loglik(
        model.windows, data, layout; external_hazard = _external_hazard(model), susceptibility
    )
end

function Distributions.loglikelihood(
        data::RoutedNetworkInfections,
        model::ModelSpec{<:RoutedNetwork};
        condition_on::ConditionOn = RecruitedIndex(),
        layout::Union{Nothing, ContactPairsLayout} = nothing
    )
    validate_infection_likelihood(model)
    for iv in model.interventions
        any(w -> w isa OnRoutes, _wrapped_interventions(iv)) && throw(
            ArgumentError(
                "the routed-network likelihood cannot represent an intervention wrapped in " *
                    "`OnRoutes`: it records no removal stretch per route, so the fit would " *
                    "treat the intervention as if it never removed anyone. Use " *
                    "pairwise_surv_loglik with an explicit effective kernel instead."
            )
        )
        answers = Bool[risk_applies(iv, w) for w in model.process.windows]
        allequal(answers) && continue
        throw(
            ArgumentError(
                "the routed-network likelihood cannot represent an intervention " *
                    "whose `risk_applies` differs between routes ($(typeof(iv))). Use " *
                    "pairwise_surv_loglik with an explicit effective kernel instead."
            )
        )
    end
    return loglikelihood(
        data, model.process; condition_on, susceptibility = model.interventions, layout
    )
end
