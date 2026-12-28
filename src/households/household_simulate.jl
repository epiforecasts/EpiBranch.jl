# ── Continuous-time (Sellke) simulation ──────────────────────────────
#
# A household outbreak is a finite, depleting clique, so it is simulated by the
# Sellke/Dijkstra construction in continuous time, which is the exact generative model
# of the pairwise likelihood. Members are processed in increasing
# infection-time order; popping the earliest pending infection makes it final,
# because any not-yet-processed infector has a later infection time, becomes
# infectious no earlier, and so reaches it later.
#
# Every other concern is the shared engine: the population is built with the
# public `new_state`/`add_individuals!`, each infected member's natural history
# (latent period, onset, recovery, …) is stamped through `resolve_transitions!`,
# and the result is an EpiBranch `SimulationState` that `linelist` renders.

"""
    simulate_once(model::HouseholdProcess, sim_opts; interventions, attributes,
                  progression, observation, recorder, rng)

Simulate a household outbreak exactly in continuous time; this is the model
the pairwise likelihood describes. The natural history and interventions come
from the caller (a bare process, or a `ModelSpec`), and the start of the
infectious period (`from`) is taken from the `progression`. Returns an EpiBranch
`SimulationState`; `linelist(state)` turns it into a table with one row per
case.

With no [`IntroductionHazard`](@ref) each household starts with one index case
at day 0 and spreads only within the household. With one, community
introductions happen over its first `until` days, which must be finite. Chosen
`initial_cases` are infected at day 0 regardless, and the hazard still acts on
everyone else from day 0. [`IntroducedCases`](@ref) infect further randomly
chosen people on their arrival days.
"""
function simulate_once(
        model::HouseholdProcess, sim_opts::SimOpts;
        interventions, attributes, progression, observation, recorder, rng
    )
    sim_opts.n_initial_given && throw(
        ArgumentError(
            "HouseholdProcess seeds one index case in every household and does not " *
                "support n_initial; use initial_cases to choose the index cases"
        )
    )
    from = something(model.from, infectious_from(progression))
    Tobs = _community_end(model)

    check_finite_community_end(_external_hazard(model), Tobs)

    state = new_state(model, progression, attributes, rng; interventions)
    add_individuals!(
        state, length(model.household_of), interventions;
        assign = _GroupAssignment((:household,), [(h,) for h in model.household_of])
    )

    initial_cases = sim_opts.initial_cases === nothing ? nothing :
        Set(sim_opts.initial_cases)
    # The keys the kernel's hazards depend on, for the race to redraw a pending
    # contact when one moves, and the projection it reads them through, so the
    # race can check that declaration against what the projection actually
    # reads.
    watched = watched_records(model.kernel)
    projection = kernel_projection(model.kernel)
    # Every household runs on one clock, so an intervention, stopping rule or
    # kernel that reads the whole population sees cases in time order.
    sellke_race!(
        state, eachindex(model.household_of), rng, sim_opts;
        from = from, until = model.until, interventions = interventions,
        risks = transmission_risks(model),
        watches = (watched,), projections = (projection,), recorder = recorder,
        seed! = (best, members, r) -> begin
            _seed_household_race!(best, members, model, state, Tobs, r, initial_cases)
            seed_observed_cases!(best, sim_opts)
        end,
        introduction = _race_introduction(model),
        arrivals = introduction_arrivals(model, sim_opts, rng),
        introduced = _find_introduction(IntroducedCases, model),
        seeded = initial_cases,
        targets = (inf, st) -> (
            (oid, state_pair_kernel(model.kernel, inf, oid, st, from))
                for oid in model.members[model.household_of[inf]] if oid != inf
        ),
        # A case's contacts are its household-mates, traced whether or not
        # transmission reached them.
        contacts = (inf, st) -> (
            oid for oid in model.members[model.household_of[inf]] if oid != inf
        )
    )

    # Apply the observation model (under-reporting, report delays), as core
    # `simulate` does. A no-op for the default `NoObservation`.
    apply_observation!(observation, state, rng)
    return state
end

# Seed one household's candidate table: a single index case drawn at time 0
# unless chosen `initial_cases` or an external hazard seed it.
function _seed_clique!(
        best, members, state, extsrc, Tobs, rng;
        initial_cases = nothing
    )
    seed_candidates!(
        (b, m, r) -> (b[rand(stream(r, :seeds, :initial_cases), 1:length(m))] = 0.0),
        best, members, state, extsrc, Tobs, rng, initial_cases
    )
    return nothing
end

# The race's `members` are every person in id order, so a household's ids are
# also its positions in `best`. Each household is seeded as its own clique, in
# household order, rather than drawing one index case across the population.
function _seed_household_race!(best, members, model, state, Tobs, rng, initial_cases)
    for hh in model.members
        _seed_clique!(
            view(best, hh), view(members, hh), state, _external_hazard(model), Tobs,
            rng; initial_cases
        )
    end
    return nothing
end
