include(joinpath(@__DIR__, "testutils", "continuous_actions.jl"))
test_continuous_vaccine_actions(k -> HouseholdProcess([4], k))

@testset "Capacity shared across households" begin
    process = HouseholdProcess([3, 3], (i, j) -> Dirac(2.0))
    clinical = clinical_presentation(incubation_period = Dirac(0.0))
    iso = Isolation(
        delay = Dirac(1.0),
        post_isolation_transmission = 1.0, duration = Inf
    )
    ct = ContactTracing(
        probability = 1.0, delay = Dirac(0.0),
        action = FlagOnly()
    )
    rv = RingVaccination(per_exposure_efficacy = 0.0, dose_delay = 2.0)
    build(p, v) = ModelSpec(
        p; attributes = clinical,
        progression = [Transition(:recovered; delay = 10.0, terminal = true)],
        interventions = [iso, ct, v]
    )
    for unused_budget in (ExpireUnused(), CarryOver()),
            wrap in (
                v -> CapacityConstrained(
                    Scheduled(v; start_after_cases = 2);
                    budget_per_period = 1.0, period = 1.0, unused_budget
                ),
                v -> Scheduled(
                    CapacityConstrained(
                        v; budget_per_period = 1.0,
                        period = 1.0, unused_budget
                    );
                    start_after_cases = 2
                ),
            )

        # A periodic budget is shared across households, and the one clock
        # they share makes its admission chronological.
        state = simulate(build(process, wrap(rv)); rng = StableRNG(32))
        @test count(is_vaccinated, individuals(state)) >= 1
        state = simulate(build(HouseholdProcess([3], (i, j) -> Dirac(2.0)), wrap(rv)); rng = StableRNG(32))
        @test count(is_vaccinated, individuals(state)) >= 1
    end
    lifetime = CapacityConstrained(rv; budget_per_period = 1.0, period = Inf)
    state = simulate(build(process, lifetime); rng = StableRNG(32))
    @test count(is_vaccinated, individuals(state)) == 1
    @test state.cumulative_cases == 6
    nested = CapacityConstrained(
        Scheduled(
            CapacityConstrained(rv; budget_per_period = 1.0, period = 1.0); start_time = 0.0
        );
        budget_per_period = 1.0
    )
    # A periodic budget nested inside a lifetime one is admitted for the same
    # reason; the outer budget caps what the inner one lets through.
    state = simulate(build(process, nested); rng = StableRNG(32))
    @test count(is_vaccinated, individuals(state)) == 1
end

include(joinpath(@__DIR__, "testutils", "structured_likelihood.jl"))
test_structured_composition(k -> HouseholdProcess([2], k), household_infections)
