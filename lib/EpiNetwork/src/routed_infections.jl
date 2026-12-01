# ── Reading a routed network outbreak back ───────────────────────────

# The data a `RoutedNetwork` outbreak is read into is EpiBranch's several-route
# infection layer, evaluated by its `pairwise_surv_loglik(windows, data)`.
const RoutedNetworkInfections = RoutedInfections

"""
    routed_network_infections(state, model::ModelSpec{<:RoutedNetwork};
                              obs_end = model.process.obs_end, followup_end = Inf)
        -> RoutedInfections
    routed_network_infections(state, process::RoutedNetwork) -> RoutedInfections

Collect who was infected when from a routed-network outbreak simulated from
`model`, with every route's own infectious window read back exactly as the
race closed it, including a lapsing removal (such as an `Isolation` with a
finite `duration`) stored in the record's `host_times` the same way
[`network_infections`](@ref) stores it, for
[`pairwise_surv_loglik`](@ref) to read back out on whichever routes are
[`removed_by_interventions`](@ref EpiBranch.removed_by_interventions).
"""
function routed_network_infections(
        state::SimulationState,
        model::ModelSpec{<:RoutedNetwork}; obs_end = model.process.obs_end,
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
        EpiBranch.proposes_own_contacts(w.reach) && throw(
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
        infection_time, is_index; obs_end, followup_end, host_times,
        seeded = EpiBranch._seeded_column(state)
    )
end

function routed_network_infections(state::SimulationState, process::RoutedNetwork; kwargs...)
    return routed_network_infections(state, ModelSpec(process); kwargs...)
end

"""
    loglikelihood(data::RoutedNetworkInfections, model::RoutedNetwork;
                  susceptibility = nothing) -> Real
    loglikelihood(data::RoutedNetworkInfections, model::ModelSpec{<:RoutedNetwork}) -> Real

Log-likelihood of routed-network outbreak data under `model`'s route windows
and community hazard: `pairwise_surv_loglik(model.windows, data; external_hazard
= model.external_hazard, susceptibility)`. For a `ModelSpec`, every intervention
must declare [`infection_likelihood_compatible`](@ref
EpiBranch.infection_likelihood_compatible), and `susceptibility` is the
model's interventions, so a vaccination in the model is evaluated from the
immunity times [`routed_network_infections`](@ref) recorded.
"""
function Distributions.loglikelihood(
        data::RoutedNetworkInfections, model::RoutedNetwork;
        susceptibility = nothing
    )
    return pairwise_surv_loglik(
        model.windows, data; external_hazard = model.external_hazard, susceptibility
    )
end

function Distributions.loglikelihood(
        data::RoutedNetworkInfections,
        model::ModelSpec{<:RoutedNetwork}
    )
    validate_infection_likelihood(model)
    return loglikelihood(data, model.process; susceptibility = model.interventions)
end
