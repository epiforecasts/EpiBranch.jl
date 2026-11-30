module EpiApproximations

using EpiBranch
using Distributions
using LinearAlgebra: LinearAlgebra, Diagonal, I, Symmetric, eigvals
using Random

# The approximations are state-space models with their own `simulate` method
# and the same accessors as the exact models, so these are extended rather than
# redefined. The remaining imports are EpiBranch internals that the
# approximations read on purpose: how a model's groups, doses and budgets are
# stored.
import EpiBranch: simulate, population_size
import EpiBranch: GroupedPopulation, SinglePopulation, add_individuals!, attributes,
    calendar_multiplier, dose_label, efficacy, group, interventions, is_eligible,
    new_state, population, process, progression, total_size, trigger_time
import EpiBranch: GroupDosing, _carries_over, _certain_probability, _closed_population,
    _cumulative_budget, _dose_time, _for_resource, _group_budgets, _group_dosing,
    _group_members, _group_name, _group_of, _group_tuples, _period_bounds,
    _period_budget, _refuse_campaign, _single_population, _state_time, _unwrap_campaign

export MeanFieldProcess, MeanFieldState, LinearNoiseProcess, LinearNoiseState
export MixingMeanFieldProcess, MixingMeanFieldState
export MixingLinearNoiseProcess, MixingLinearNoiseState
export DoseAllocation, TriggeredInPriority, SplitByGroupSize, SplitBySusceptibles
export ImmuneShare, ImmuneCount
export HybridProcess, HybridState

include("population_dynamics.jl")
include("mixing_vaccination.jl")
include("mixing_population_dynamics.jl")
include("hybrid.jl")

end # module
