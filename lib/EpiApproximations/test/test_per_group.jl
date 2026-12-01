using Distributions
using StableRNGs

# Triggers the doses of a group at a fixed calendar day.
struct _PerGroupEligibleAt <: EpiBranch.TraceEligibility
    time::Float64
end
EpiBranch.trigger_time(e::_PerGroupEligibleAt, infector, state) = e.time

const _PG_NAMES = ["under5", "over5"]

_pg_gv(key; eligibility = _PerGroupEligibleAt(30.0)) = GroupVaccination(;
    efficacy = 0.9, group_key = key, eligibility
)

# A population of mixing groups.
function _pg_mixing_spec(ivs; n = 2_000, names = _PG_NAMES)
    clinical = clinical_presentation(incubation_period = Dirac(0.0), prob_asymptomatic = 0.0)
    return ModelSpec(
        MixingProcess(;
            population = Population([n, n]; groups = names), mixing_by = (:age,),
            mixing = FrequencyDependent([0.5 0.1; 0.1 0.5])
        );
        progression = [Transition(:recovered; rate = 0.2, terminal = true)],
        attributes = clinical, interventions = ivs
    )
end

@testset "A budget per group" begin
    @testset "the mixing approximations read each group's own budget" begin
        iv(budget; kwargs...) = CapacityConstrained(
            _pg_gv(:age; eligibility = OnSymptomOnset()); budget_per_period = budget, kwargs...
        )
        run(budget; allocation = TriggeredInPriority(), kwargs...) = simulate(
            MixingMeanFieldProcess(
                _pg_mixing_spec([iv(budget; kwargs...)]); removal_rate = 0.2, allocation
            ); n_initial = 20, max_time = 30.0
        )
        state = run(PerGroup(:under5 => 40.0, :over5 => 70.0))
        @test state.D[1] ≈ 40
        @test state.D[2] ≈ 70
        @test_throws ArgumentError run(PerGroup(:under5 => 40.0))

        # A budget per period and group is a daily rate to each group.
        state = run(
            PerGroup(:under5 => 5.0, :over5 => Steps([5.0], [0.0, 10.0])); period = 1.0,
            allocation = SplitByGroupSize()
        )
        @test state.D[1] > 0 && state.D[2] > 0
        @test state.D[2] > state.D[1]
    end
end
