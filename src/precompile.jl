using PrecompileTools: @compile_workload, @setup_workload

# Runs the common entry points once at precompilation, with the default
# random number generator the engine specialises on.
@setup_workload begin
    @compile_workload begin
        bp = BranchingProcess(NegBin(2.5, 0.16), LogNormal(1.6, 0.5))
        simulate(bp, 10)

        model = ModelSpec(
            bp;
            interventions = [
                Isolation(delay = Exponential(2.0), duration = 7.0),
                ContactTracing(
                    probability = 0.5, delay = Exponential(1.5),
                    action = Quarantine(duration = 7.0)
                )
            ],
            attributes = clinical_presentation(incubation_period = LogNormal(1.5, 0.5))
        )
        state = simulate(model, 10; max_cases = 200)
        linelist(state[1])
        chain_statistics(state)

        adjacency = [[2, 5], [1, 3], [2, 4], [3, 5], [4, 1]]
        simulate(
            ModelSpec(
                NetworkProcess(adjacency, Exponential(2.0));
                progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)]
            ), 1
        )
        simulate(
            ModelSpec(
                HouseholdProcess(fill(4, 5), Exponential(4.0));
                progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)]
            ), 1
        )
    end
end
