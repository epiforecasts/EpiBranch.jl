# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# Benchmark suite definition. Build a BenchmarkTools `BenchmarkGroup` named
# `SUITE`; the managed `run.jl` / `compare.jl` consume it. Edit freely.
#
# One flat group, with the area in each name. `compare_comment` files every
# benchmark that is not an AD-gradient one under a single heading of its own
# choosing, so a group named here would not reach the comment and a reader
# would see a simulation regression under a heading about evaluation.

using BenchmarkTools
using Distributions
using StableRNGs
using EpiBranch

const SUITE = BenchmarkGroup()

# A fixed graph, so a timing shift means the engine changed rather than the
# population did.
function fixed_graph(n, degree; seed = 42)
    rng = StableRNG(seed)
    adjacency = [Int[] for _ in 1:n]
    seen = Set{Tuple{Int, Int}}()
    while length(seen) < (n * degree) ÷ 2
        i, j = rand(rng, 1:n), rand(rng, 1:n)
        i == j && continue
        a, b = minmax(i, j)
        (a, b) in seen && continue
        push!(seen, (a, b))
        push!(adjacency[a], b)
        push!(adjacency[b], a)
    end
    return adjacency
end

const GRAPH = fixed_graph(200, 6)
const PROGRESSION = [Transition(:recovered; delay = 3.0, terminal = true)]

# The Sellke race over a network, which is the engine's hot path.
network_model(kernel) = ModelSpec(NetworkProcess(GRAPH, kernel); progression = PROGRESSION)

SUITE["simulation: network, shared kernel"] = @benchmarkable simulate(
    $(network_model(Exponential(1.2))); initial_cases = [1], rng = StableRNG(1)
)

# Mass action samples only the pairs with a contact, so a run costs per contact
# rather than per pair; per-individual traits must keep it that way.
homogeneous_model(attributes) = ModelSpec(
    HomogeneousProcess(; transmission_rate = 2.5, population_size = 20_000);
    progression = PROGRESSION, attributes
)

SUITE["simulation: homogeneous"] = @benchmarkable simulate(
    $(homogeneous_model(NoAttributes())); n_initial = 20, rng = StableRNG(1)
)

SUITE["simulation: homogeneous, susceptibility trait"] = @benchmarkable simulate(
    $(homogeneous_model(transmission_traits(susceptibility = 0.9)));
    n_initial = 20, rng = StableRNG(1)
)

# A window that never closes would have each case contact every member; the
# time limit bounds the window the pairs are sampled over.
SUITE["simulation: homogeneous SI, max_time"] = @benchmarkable simulate(
    $(
        ModelSpec(
            HomogeneousProcess(; transmission_rate = 2.0, population_size = 50_000);
            progression = Transition[]
        )
    ); n_initial = 50, rng = StableRNG(1), max_time = 3.0
)

SUITE["simulation: households"] = @benchmarkable simulate(
    $(
        ModelSpec(
            HouseholdProcess(fill(4, 300), Weibull(1.5, 3.0));
            progression = PROGRESSION
        )
    ); rng = StableRNG(1)
)

# `BranchingProcess` on the continuous-time race. Timed with and without
# interventions, since an intervention adds a state read and a policy check
# to every case the race settles.
const BP_OFFSPRING = NegBin(2.5, 0.16)
const BP_GT = LogNormal(1.6, 0.5)

SUITE["simulation: branching process, 1000 short chains"] = @benchmarkable simulate(
    $(BranchingProcess(NegBin(0.8, 0.5))), 1000; rng = StableRNG(1)
)

SUITE["simulation: branching process"] = @benchmarkable simulate(
    $(ModelSpec(BranchingProcess(BP_OFFSPRING, BP_GT); progression = PROGRESSION));
    n_initial = 5, max_cases = 2000, rng = StableRNG(1)
)

SUITE["simulation: branching process, counts"] = @benchmarkable simulate(
    $(BranchingProcess(NegBin(1.1, 0.5), DiscreteNonParametric(1:3, [0.3, 0.5, 0.2])));
    n_initial = 4, max_time = 60, max_cases = nothing, max_generations = nothing,
    rng = StableRNG(1)
)

const BP_CLINICAL = clinical_presentation(incubation_period = LogNormal(1.5, 0.5))
const BP_ISOLATION = Isolation(
    delay = LogNormal(1.0, 0.5), duration = Inf
)
const BP_CONTACT_TRACING = ContactTracing(
    probability = 0.5, delay = Exponential(2.0),
    action = Quarantine(duration = Inf)
)

SUITE["simulation: branching process, interventions"] = @benchmarkable simulate(
    $(
        ModelSpec(
            BranchingProcess(BP_OFFSPRING, BP_GT); progression = PROGRESSION,
            interventions = [BP_ISOLATION, BP_CONTACT_TRACING],
            attributes = BP_CLINICAL
        )
    ); n_initial = 5, max_cases = 2000, rng = StableRNG(1)
)

# A large outbreak in which traced contacts far outnumber the places. Most are
# refused, and each deferral searches the stays held on the resource. Isolation
# reaches only some cases, so the outbreak keeps growing.
const BP_HELD_ISOLATION = Isolation(
    delay = LogNormal(1.0, 0.5), duration = 14.0, test_sensitivity = 0.3
)
const BP_HELD_TRACING = HeldCapacity(
    ContactTracing(OnSymptomOnset(), 0.4, Exponential(2.0), Quarantine(duration = 14.0));
    capacity = 50, hold = 14.0, on_refusal = DeferRefused()
)

SUITE["simulation: branching process, HeldCapacity with DeferRefused"] = @benchmarkable simulate(
    $(
        ModelSpec(
            BranchingProcess(NegBin(12.0, 0.5), BP_GT); progression = PROGRESSION,
            interventions = [BP_HELD_ISOLATION, BP_HELD_TRACING], attributes = BP_CLINICAL
        )
    ); n_initial = 20, max_cases = 1000, rng = StableRNG(1)
)

# A `PairKernel` with a projection re-reads host records as the outbreak runs.
# Its cost depends on how often a record moves, so it is benchmarked with and
# without an intervention that moves one.
const LIVE_KERNEL = PairKernel(
    (c, a, b) -> Exponential(1.2);
    state = ind -> (tag = get(ind.state, :tag, 0.0)::Float64,), watches = (:tag,)
)

SUITE["simulation: network, live kernel"] = @benchmarkable simulate(
    $(network_model(LIVE_KERNEL)); initial_cases = [1], rng = StableRNG(1)
)

struct BenchmarkPolicy <: AbstractIntervention end
function EpiBranch.resolve_individual!(::BenchmarkPolicy, ind, state)
    state.cumulative_cases == 5 || return nothing
    for person in individuals(state)
        person.state[:tag] = ind.infection_time
    end
    return nothing
end

SUITE["simulation: network, live kernel with policy"] = @benchmarkable simulate(
    $(
        ModelSpec(
            NetworkProcess(GRAPH, LIVE_KERNEL); progression = PROGRESSION,
            interventions = [BenchmarkPolicy()]
        )
    ); initial_cases = [1], rng = StableRNG(1)
)

# The pairwise survival likelihood, which inference evaluates repeatedly. The
# compiled layout is reused across evaluations, so both are timed.
const LIK_MODEL = network_model(Exponential(1.2))
const LIK_DATA = network_infections(
    simulate(LIK_MODEL; initial_cases = [1], rng = StableRNG(1)), LIK_MODEL
)
const LIK_LAYOUT = compile_contact_pairs(LIK_DATA)

SUITE["evaluation: compile_contact_pairs"] = @benchmarkable compile_contact_pairs($LIK_DATA)
SUITE["evaluation: pairwise_surv_loglik"] = @benchmarkable pairwise_surv_loglik(
    $(Exponential(1.2)), $LIK_DATA, $LIK_LAYOUT
)

# Closed-form analytics. `chain_size_distribution` returns a law rather than
# computing one, so the size law is timed by evaluating it.
SUITE["evaluation: extinction_probability"] = @benchmarkable extinction_probability(
    $(BranchingProcess(Poisson(1.5)))
)
const CHAIN_LAW = chain_size_distribution(BranchingProcess(Poisson(0.8)))
SUITE["evaluation: chain size loglikelihood"] = @benchmarkable loglikelihood(
    $CHAIN_LAW, $(collect(1:50))
)

const CHAIN_SIZES_DATA = ChainSizes(repeat([1, 1, 1, 2, 3, 1, 5, 2, 1, 8], 100))
SUITE["evaluation: ChainSizes loglikelihood"] = @benchmarkable loglikelihood(
    $CHAIN_SIZES_DATA, $(NegBin(0.8, 0.5))
)

# The Poisson mixtures have no closed-form mass function, so each count costs
# a quadrature. A large count is timed as well as a small one because the
# integrand is narrower there.
const POIS_LOGNORMAL = PoissonLognormal(-0.5, 1.0)
const POIS_WEIBULL = PoissonWeibull(0.7, 1.0)
SUITE["evaluation: PoissonLognormal pdf"] = @benchmarkable pdf($POIS_LOGNORMAL, 5)
SUITE["evaluation: PoissonLognormal pdf, large count"] = @benchmarkable pdf($POIS_LOGNORMAL, 500)
SUITE["evaluation: PoissonWeibull pdf"] = @benchmarkable pdf($POIS_WEIBULL, 5)
SUITE["evaluation: PoissonWeibull pdf, large count"] = @benchmarkable pdf($POIS_WEIBULL, 500)
