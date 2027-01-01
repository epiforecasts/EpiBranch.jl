# ── Continuous-time (Sellke) simulation over the graph ───────────────
#
# A rate-based network outbreak is simulated by the same Sellke/Dijkstra
# race as HouseholdProcess, but run once over *all* nodes with each node's
# graph neighbours as its contacts (rather than once per household clique).
# Nodes are processed in increasing infection-time order; popping the
# earliest pending infection makes it final. Every other concern is the
# shared engine: the population is built with `new_state` and, by default,
# `lazily_populate!`, each infected node's natural history is stamped through
# the primitive's `resolve_transitions!`, and the result is an EpiBranch
# `SimulationState` that `linelist` renders.

"""
    simulate_once(model::NetworkProcess, sim_opts; interventions, attributes,
                  progression, observation, recorder, rng)

Simulate a network outbreak exactly in continuous time, with the natural
history and interventions supplied by the caller (a bare process, or a
`ModelSpec`). The start of the infectious period (`from`) is taken from the
`progression`. Returns an EpiBranch `SimulationState`; `linelist(state)` turns
it into a table.

With no [`IntroductionHazard`](@ref), `sim_opts.n_initial` different people are
infected at day 0 and the outbreak spreads along the network. With one,
community introductions happen over its first `until` days, which must be finite
(otherwise everyone would eventually be infected from outside). Chosen
`initial_cases` are infected at day 0 regardless, and the hazard still acts on
everyone else from day 0. [`IntroducedCases`](@ref) infect further randomly
chosen people on their arrival days.
"""
function simulate_once(
        model::NetworkProcess, sim_opts::SimOpts;
        interventions, attributes, progression, observation, recorder, rng
    )
    _has_mixing(model) && return _simulate_routed(
        _routed_view(model), model.background, sim_opts;
        interventions, attributes, progression, observation, recorder, rng
    )
    from = resolved_from(model, progression)
    Tobs = _community_end(model)
    n_initial = sim_opts.n_initial

    state = new_state(model, progression, attributes, rng; interventions)
    n = length(model.adjacency)
    lazily_populate!(state, n, interventions)

    check_finite_community_end(_external_hazard(model), Tobs)
    sellke_race!(
        state, 1:n, rng, sim_opts;
        from = from, until = model.window.until, interventions = interventions,
        risks = transmission_risks(model),
        watches = (watched_records(model.edge_kernel),),
        projections = (kernel_projection(model.edge_kernel),), recorder = recorder,
        seed! = (best, members, r) -> begin
            _seed_network!(
                best, members, state, _external_hazard(model), n_initial, Tobs, r;
                initial_cases = sim_opts.initial_cases,
                n_initial_given = sim_opts.n_initial_given
            )
            seed_observed_cases!(best, sim_opts)
        end,
        introduction = _race_introduction(model),
        arrivals = introduction_arrivals(model, sim_opts, rng),
        introduced = _find_introduction(IntroducedCases, model),
        background = _background_run(model.background),
        seeded = sim_opts.initial_cases,
        targets = _network_targets(model, from),
        transmission = model.edge_kernel,
        # Infected neighbours stay in `targets`: `HostImmunity` holds them back
        # until `susceptible_again_time`, after which they can be reinfected.
        # Tracing reads the adjacency directly.
        contacts = (inf, st) -> _contacts(model.adjacency, inf)
    )

    # Apply the observation model (under-reporting, report delays), as core
    # `simulate` does. A no-op for the default `NoObservation`.
    apply_observation!(observation, state, rng)
    return state
end

function _network_targets(model::NetworkProcess, from)
    return (inf, st) -> (
        (nb, _edge_kernel(model, inf, k, nb, st, from))
            for (k, nb) in enumerate(_contacts(model.adjacency, inf))
    )
end

function continuation_transmission(model::NetworkProcess, state, continuation)
    _has_mixing(model) && return _marked_transmission(continuation)
    model.edge_kernel === continuation.transmission && return nothing
    from = resolved_from(model, state.transitions)
    window = continuation.rts[1][1]
    return (;
        routes = ((window, _network_targets(model, from)),),
        watches = (watched_records(model.edge_kernel),),
        projections = (kernel_projection(model.edge_kernel),),
        transmission = model.edge_kernel,
        background = continuation.background,
    )
end

# Seed the candidate table over all nodes: `n_initial` distinct random nodes at
# time 0 unless chosen `initial_cases` or an external hazard seed it.
function _seed_network!(
        best, members, state, extsrc, n_initial, Tobs, rng;
        initial_cases = nothing, n_initial_given = false
    )
    seed_candidates!(
        best, members, state, extsrc, Tobs, rng, initial_cases
    ) do b, m, r
        n_initial_given && n_initial > length(m) &&
            throw(ArgumentError("n_initial cannot exceed the number of nodes ($(length(m)))"))
        for id in _distinct_draw(r, length(m), min(n_initial, length(m)))
            b[id] = 0.0
        end
    end
    return nothing
end
