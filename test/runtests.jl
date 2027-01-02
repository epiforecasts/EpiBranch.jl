using Test
using EpiBranch
# Non-exported chain-size types, reached in production via chain_size_distribution.
using EpiBranch: GammaBorel, PoissonGammaChainSize
using Distributions
using Random
using StableRNGs
# Activates the serial_interval(model, infector, infectee) extension method.
# Not loaded on Julia 1.10, where these packages pull in EpiAwareADTools 0.1.
# Its xlogy rule clashes with the Mooncake rule.
const RUN_SERIAL_INTERVAL = VERSION >= v"1.11"
if RUN_SERIAL_INTERVAL
    using CensoredDistributions
    using ConvolvedDistributions
end

include("testutils/sim_analytical_consistency.jl")
include("testutils/progression.jl")
include("testutils/protect_from_exposure.jl")
include("testutils/structured_helpers.jl")
include("testutils/titre_vaccine.jl")

# CI runs one job per group to keep each job well within its timeout.
# `EPIBRANCH_TEST_GROUP` selects a group; `Pkg.test()` without it runs
# every file. A new file goes in the group matching its subject: engine
# (core engine and transitions), ad (automatic differentiation), population
# (density dependence, structure, populations, mixing, count-level
# simulation, data handling), interventions, analytical (closed forms, chain statistics,
# multitype models), inference (likelihoods) or reactant (the Reactant
# backend, which CI runs in a job of its own, outside `Pkg.test()`). Keep the
# running times of the groups close.
const TEST_GROUPS = (
    engine = [
        "test_types.jl",
        "test_signals.jl",
        "test_case_definition.jl",
        "test_streams.jl",
        "test_branching_process.jl",
        "test_introductions.jl",
        "test_attributes.jl",
        "test_asymptomatic_links.jl",
        "test_settle_case.jl",
        "test_stopping_rules.jl",
        "test_constant_validation.jl",
        "test_transitions.jl",
        "test_infectiousness.jl",
        "test_renewal_offspring.jl",
        "test_count_simulation.jl",
        "test_count_immune.jl",
        "test_engine_support.jl",
        "test_event_queue.jl",
        "test_route_windows.jl",
        "test_release_metadata.jl",
    ],
    ad = [
        "test_ad.jl",
    ],
    population = [
        "test_density_dependent.jl",
        "test_structure_driven.jl",
        "test_reinfection.jl",
        "test_homogeneous.jl",
        "test_mixing.jl",
        "test_fixed_population_seams.jl",
        "test_population.jl",
        "test_contact_matrices.jl",
        "test_branching_process_keywords.jl",
        "test_continuation.jl",
        "test_observed_cases.jl",
        "test_state_space.jl",
        "test_linelist.jl",
        "test_data_from_tables.jl",
        "test_incidence.jl",
        "test_plots.jl",
        "test_network_process.jl",
        "test_continue_with_infections.jl",
        "test_continue_with_introductions.jl",
        "test_graphs_ext.jl",
        "test_network_actions.jl",
        "test_household_process.jl",
        "test_household_initial_cases.jl",
        "test_household_reinfection.jl",
        "test_household_actions.jl",
        "test_household_vaccine_mode.jl",
        "test_household_external_hazard.jl",
    ],
    interventions = [
        "test_quality.jl",
        "test_interventions.jl",
        "test_case_hooks.jl",
        "test_group_vaccination.jl",
        "test_mass_vaccination_doses.jl",
        "test_vaccine_effect.jl",
        "test_capacity_constrained.jl",
        "test_held_capacity.jl",
        "test_public_coordination.jl",
        "test_guide_names_public.jl",
        "test_intervention_actions.jl",
        "test_competing_risks.jl",
        "test_ct_seams.jl",
        "test_behaviour_traits.jl",
        "test_source_tracing.jl",
        "test_composable_eligibility.jl",
        "test_isolation_seams.jl",
        "test_leaky_quarantine.jl",
        "test_prevents_contact.jl",
        "test_testing.jl",
        "test_funeral.jl",
        "test_reinfection_quarantine.jl",
        "test_abort_infection.jl",
        "test_prevent_symptoms.jl",
        "test_per_group.jl",
        "test_outside_structure.jl",
        "test_plot_recipe.jl",
    ],
    analytical = [
        "test_model_spec.jl",
        "test_chains.jl",
        "test_generation_intervals.jl",
        "test_analytical.jl",
        "test_closed_form_checks.jl",
        "test_n_initial_extinction.jl",
        "test_poisson_mixtures.jl",
        "test_incidence_moments.jl",
        "test_multitype.jl",
        "test_multitype_analytical.jl",
        "test_integration.jl",
        "test_r_targets.jl",
        "test_seeding_helpers.jl",
        "test_examples.jl",
        "test_decision_gradient.jl",
    ],
    inference = [
        "test_likelihood_dists.jl",
        "test_tabulated_loglik.jl",
        "test_pairwise_likelihood.jl",
        "test_progression_likelihood.jl",
        "test_serial_interval.jl",
        "test_vaccine_likelihood.jl",
        "test_likelihood_compatibility.jl",
        "test_stochastic_ad.jl",
        "test_pair_kernels.jl",
        "test_network_likelihood.jl",
        "test_mass_action_likelihood.jl",
        "test_local_likelihood.jl",
        "test_routed_network_likelihood.jl",
        "test_network_vaccine_likelihood.jl",
        "test_network_pair_kernels.jl",
        "test_household_vaccine_likelihood.jl",
        "test_household_isolation_duration_likelihood.jl",
        "test_household_final_status_likelihood.jl",
        "test_household_pair_kernels.jl",
        "test_profile_kernel.jl",
        "test_incomplete_family_ad.jl",
        "test_score_function.jl",
    ],
    reactant = [
        "test_reactant.jl",
    ],
)

const TEST_GROUP = Symbol(get(ENV, "EPIBRANCH_TEST_GROUP", "all"))
TEST_GROUP == :all || haskey(TEST_GROUPS, TEST_GROUP) ||
    error("EPIBRANCH_TEST_GROUP must be one of $(join(keys(TEST_GROUPS), ", ")) or all")

@testset "EpiBranch" begin
    for group in keys(TEST_GROUPS)
        TEST_GROUP in (:all, group) || continue
        @testset "$group" begin
            for file in TEST_GROUPS[group]
                file == "test_serial_interval.jl" && !RUN_SERIAL_INTERVAL && continue
                include(file)
            end
        end
    end
end
