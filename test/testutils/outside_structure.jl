# A structure written as a user would write it, from outside the package: a
# ring of people, each able to infect the two neighbours after a delay drawn
# from `kernel`. It is evaluated in a scope that has only `using EpiBranch`, and
# test_outside_structure.jl checks with ExplicitImports that every other
# EpiBranch name it reaches is public, so the extension seams stay reachable.

import EpiBranch: FixedPopulationProcess, population_size, new_state,
    apply_observation!, simulate_once, SimOpts, infectious_from,
    lazily_populate!, sellke_race!, transmission_risks, seed_candidates!,
    supplies_contacts, supports_initial_cases, process_window

struct RingProcess{K <: ContinuousUnivariateDistribution} <: FixedPopulationProcess
    n::Int
    kernel::K
end

population_size(::RingProcess) = NoPopulation()
# The infectious window opens where the progression says and closes on removal.
process_window(::RingProcess) = (nothing, (:recovered, :died, :isolated))
supplies_contacts(::RingProcess) = true
supports_initial_cases(::RingProcess) = true

_ring_neighbours(m::RingProcess, i) = (i == 1 ? m.n : i - 1, i == m.n ? 1 : i + 1)

# Infect the first `n_initial` people at day 0, unless `initial_cases` chose them.
function _seed_ring!(best, members, state, sim_opts, rng)
    seed_candidates!(
        best, members, state, 0.0, Inf, rng, sim_opts.initial_cases
    ) do b, m, _
        for id in 1:min(sim_opts.n_initial, length(m))
            b[id] = 0.0
        end
    end
    return nothing
end

function simulate_once(
        model::RingProcess, sim_opts::SimOpts;
        interventions, attributes, progression, observation, recorder, rng
    )
    from = infectious_from(progression)
    state = new_state(model, progression, attributes, rng)
    lazily_populate!(state, model.n, interventions)
    sellke_race!(
        state, collect(1:(model.n)), rng, sim_opts;
        from = from, until = (:recovered, :died, :isolated),
        interventions = interventions, risks = transmission_risks(model),
        recorder = recorder,
        seed! = (best, members, r) -> _seed_ring!(best, members, state, sim_opts, r),
        seeded = sim_opts.initial_cases,
        targets = (inf, st) -> ((nb, model.kernel) for nb in _ring_neighbours(model, inf)),
        contacts = (inf, st) -> collect(_ring_neighbours(model, inf))
    )
    apply_observation!(observation, state, rng)
    return state
end
