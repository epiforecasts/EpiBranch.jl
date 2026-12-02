module EpiNetwork

using EpiBranch
using Distributions
using Random

# `NetworkProcess` describes the transmission alone over EpiBranch's continuous-time
# simulation surface: it builds a population with `new_state`/`add_individuals!`
# and runs the shared `simulate_once` seam, deriving the infectious window from the
# progression composed onto it with a `ModelSpec`. `import` is needed for the
# methods we add to (`population_size`, `simulate_once`); the rest are pulled in
# because they are not brought into scope by `using EpiBranch`.
import EpiBranch: population_size, new_state, add_individuals!, apply_observation!,
    simulate_once, SimOpts, infectious_from,
    honours_termination_controls, validate_process_windows,
    warn_uncovered_terminal_states, FixedPopulationProcess, supports_initial_cases,
    _state_real
# The infection layer is built and read out of a simulation by EpiBranch's
# helpers, which close each node's window where the simulator's race does. The
# simulator and the likelihood share EpiBranch's community-hazard helpers as
# well, and agree on when that term applies and what it is.
import EpiBranch: infection_layer_columns, _infection_layer_fields,
    layer_host_times, _ext_active, _ext_survival_of, _ext_prepare,
    _ext_draw, _ext_partype, _check_external, _check_obs_end, _normalise_external, validate_infection_likelihood

export NetworkProcess, RoutedNetwork
export NetworkInfections, network_infections
export RoutedNetworkInfections, routed_network_infections
export pairwise_surv_loglik, compile_contact_pairs

include("network_process.jl")
include("routed_network.jl")
include("network_simulate.jl")
include("likelihood.jl")
include("routed_infections.jl")

end # module
