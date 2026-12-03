# A model whose `single_type_offspring` raises something other than
# `ArgumentError`/`MethodError`, to check that `has_single_type_law` lets it through.
struct _BrokenOffspringModel <: EpiBranch.TransmissionModel end
EpiBranch.single_type_offspring(::_BrokenOffspringModel) = error("broken")

# A progression transition that has not declared `offspring_law_unchanged`,
# to check it gets the conservative default rather than the built-ins' `true`.
struct _UndeclaredTransition <: EpiBranch.AbstractClinicalTransition end

@testset "Types" begin
    @testset "NegBin convenience constructor" begin
        d = NegBin(2.5, 0.16)
        @test d isa NegativeBinomial
        @test mean(d) ≈ 2.5 atol = 0.01
        @test_throws ArgumentError NegBin(-1.0, 0.5)
        @test_throws ArgumentError NegBin(2.0, -0.1)
    end

    @testset "resolve and sample_value" begin
        @testset "A number resolves to a Dirac at that number" begin
            @test EpiBranch.resolve(3.0) == Dirac(3.0)
            @test EpiBranch.sample_value(3.0, StableRNG(1)) == 3.0
        end

        @testset "A distribution resolves to itself" begin
            d = Gamma(2.0, 1.0)
            @test EpiBranch.resolve(d) === d
            @test EpiBranch.sample_value(d, StableRNG(1)) ≈ rand(StableRNG(1), d)
        end

        @testset "A Conditional resolves to the distribution its function returns" begin
            ind = Individual(; id = 1)
            ind.state[:scale] = 2.0
            latent = Conditional(i -> Gamma(5.95, i.state[:scale]))
            @test EpiBranch.resolve(latent, ind) == Gamma(5.95, 2.0)
            @test EpiBranch.sample_value(latent, StableRNG(1), ind) ≈
                rand(StableRNG(1), Gamma(5.95, 2.0))
        end

        @testset "A plain (rng, args...) function still works, unsampled" begin
            f(rng, ind) = ind.state[:scale] * 2
            ind = Individual(; id = 1)
            ind.state[:scale] = 3.0
            @test EpiBranch.sample_value(f, StableRNG(1), ind) == 6.0

            # `resolve` wraps it rather than calling it: no density, only `rand`.
            adapter = EpiBranch.resolve(f, ind)
            @test rand(StableRNG(1), adapter) == 6.0
            @test !applicable(logpdf, adapter, 6.0)
        end
    end

    @testset "Individual construction" begin
        ind = Individual(; id = 1, infection_time = 0.0)
        @test ind.id == 1
        @test ind.parent_id == 0
        @test ind.generation == 0
        @test ind.susceptibility == 1.0
        @test ind.infectiousness == 1.0
        @test isempty(ind.secondary_case_ids)
        @test ind.state isa AbstractDict{Symbol, Any}
    end

    @testset "Individual state store" begin
        s = EpiBranch.IndividualState{Float64}()
        s[:onset_time] = 2.5
        s[:age] = 30
        s[:traced] = true
        s[:label] = "a"
        # Each value comes back as the type it was stored as.
        @test s[:onset_time] === 2.5
        @test s[:age] === 30
        @test s[:traced] === true
        @test s[:label] == "a"
        @test length(s) == 4
        @test collect(keys(s)) == [:onset_time, :age, :traced, :label]
        # Overwriting moves a key between a time and any other value.
        s[:onset_time] = missing
        @test s[:onset_time] === missing
        s[:age] = 31.0
        @test s[:age] === 31.0
        @test get(s, :absent, :none) === :none
        @test get(() -> 0, s, :absent) == 0
        @test get!(s, :count, 1) == 1 && s[:count] == 1
        @test get!(() -> 2, s, :count) == 1
        @test_throws KeyError s[:absent]
        @test pop!(s, :count) == 1 && !haskey(s, :count)
        @test pop!(s, :absent, nothing) === nothing
        delete!(s, :label)
        @test !haskey(s, :label) && length(s) == 3
        # A copy is independent of the original.
        c = copy(s)
        c[:age] = 0.0
        @test s[:age] === 31.0
        @test isequal(Dict(s), Dict{Symbol, Any}(:onset_time => missing, :age => 31.0, :traced => true))
        empty!(s)
        @test isempty(s)
        # A value of another number type keeps its own type.
        d = EpiBranch.IndividualState{Float32}()
        d[:t] = 1.0
        @test d[:t] === 1.0
        d[:t] = 1.0f0
        @test d[:t] === 1.0f0
        @test EpiBranch._state_real(d, :t, Inf) === 1.0f0
        @test EpiBranch._state_real(d, :absent, Inf) === Inf32
        # A time is boxed at most once for reads through the dictionary
        # interface, however often it is read.
        firstread(s) = @allocated get(s, :t, 0.0)::Float64
        reread(s) = @allocated get(s, :t, 0.0)::Float64
        r = EpiBranch.IndividualState{Float64}()
        r[:t] = 1.5
        firstread(EpiBranch.IndividualState{Float64}(:t => 0.5))
        @test firstread(r) <= sizeof(Float64) + 8
        @test reread(r) == 0
        # The engine's own read takes the unboxed field even once a read
        # through the dictionary has boxed a copy beside it. The two are made
        # to differ here only so the test can tell which one is read.
        twofold = EpiBranch.IndividualState{Float64}([EpiBranch._Slot{Float64}(:t, 1.0, 2.0)])
        @test EpiBranch._state_real(twofold, :t, Inf) === 2.0
        @test r[:t] === 1.5 && EpiBranch._state_real(r, :t, Inf) === 1.5
        r[:t] = 2.5
        @test r[:t] === 2.5
    end

    @testset "IndividualState capacity doubles as it grows" begin
        s = EpiBranch.IndividualState{Float64}()
        keys = [Symbol(:k, i) for i in 1:40]
        for (i, k) in enumerate(keys)
            s[k] = i % 2 == 0 ? float(i) : i
            # Room stays within a factor of two of the keys held.
            if VERSION >= v"1.11"
                @test length(s.slots.ref.mem) <= max(4, 2 * length(s))
            end
        end
        @test length(s) == 40
        @test collect(Base.keys(s)) == keys
        @test s[:k7] === 7 && s[:k8] === 8.0
    end

    @testset "Lazy population" begin
        # A transmission model's own `simulate_once` is the only caller that
        # normally reaches `lazily_populate!`; these exercise it directly, as
        # a new transmission model's `initialise_state` would.
        state = EpiBranch.new_state(
            BranchingProcess(Poisson(2.0), Exponential(5.0)), AbstractClinicalTransition[],
            NoAttributes(), Xoshiro(1)
        )
        EpiBranch.lazily_populate!(state, 5, AbstractIntervention[])
        @test length(individuals(state)) == 5
        # Every slot shares the one placeholder: never infected, untouched
        # by any intervention, at neutral susceptibility and infectiousness.
        placeholder = individuals(state)[1]
        @test all(ind -> ind === placeholder, individuals(state))
        @test !is_infected(placeholder)
        @test placeholder.susceptibility == 1 && placeholder.infectiousness == 1

        # The first read of a slot creates a real, distinct person there;
        # reading it again leaves that person alone rather than redrawing.
        first_read = realise!(state, 3)
        @test first_read !== placeholder
        @test first_read.id == 3
        @test individuals(state)[3] === first_read
        @test realise!(state, 3) === first_read

        # `realise!` creates everyone left, and is a no-op on a model that
        # was never set up lazily in the first place.
        realise!(state)
        @test all(ind -> ind !== placeholder, individuals(state))
        @test [ind.id for ind in individuals(state)] == 1:5

        eager_state = EpiBranch.new_state(
            BranchingProcess(Poisson(2.0), Exponential(5.0)), AbstractClinicalTransition[],
            NoAttributes(), Xoshiro(1)
        )
        EpiBranch.add_individuals!(eager_state, 3, AbstractIntervention[])
        before = copy(individuals(eager_state))
        realise!(eager_state)
        @test individuals(eager_state) == before
        @test realise!(eager_state, 2) === individuals(eager_state)[2]
    end

    @testset "Individual with state" begin
        s = Dict{Symbol, Any}(:age => 30, :isolated => true)
        ind = Individual(; id = 1, state = s)
        @test ind.state[:age] == 30
        @test is_isolated(ind)
    end

    @testset "State accessors with defaults" begin
        ind = Individual(; id = 1)
        @test !is_isolated(ind)
        @test isolation_time(ind) == Inf
        @test isnan(onset_time(ind))
        @test !is_traced(ind)
        @test !is_asymptomatic(ind)
        @test !is_test_positive(ind)
    end

    @testset "BranchingProcess construction" begin
        model = BranchingProcess(NegBin(2.5, 0.16), LogNormal(1.6, 0.5))
        @test single_type_offspring(model) isa NegativeBinomial
        @test model.infectiousness[1].kernel isa Distribution
        @test EpiBranch.population(model) isa NoPopulation
    end

    @testset "has_single_type_law" begin
        # A single-type offspring law with a `chain_size_distribution` method.
        model = BranchingProcess(NegBin(2.5, 0.16), LogNormal(1.6, 0.5))
        @test EpiBranch.has_single_type_law(model)

        # The hitting-time theorem gives every discrete offspring law a
        # chain_size_distribution, Binomial included, so this is now true too.
        binomial_model = BranchingProcess(Binomial(5, 0.3))
        @test EpiBranch.has_single_type_law(binomial_model)

        # `single_type_offspring` throwing `ArgumentError` (multi-type offspring).
        multi_type_model = BranchingProcess(
            [0.4 0.2; 0.1 0.3], R -> Poisson(R), Exponential(5.0)
        )
        @test !EpiBranch.has_single_type_law(multi_type_model)

        # Any other exception from `single_type_offspring` propagates unchanged.
        @test_throws ErrorException EpiBranch.has_single_type_law(_BrokenOffspringModel())
    end

    @testset "offspring_law_unchanged" begin
        # Conservative default for an undeclared transmission model.
        @test !EpiBranch.offspring_law_unchanged(_BrokenOffspringModel())
        # An unlimited population and a window with no `until` leave the
        # offspring law as drawn.
        @test EpiBranch.offspring_law_unchanged(
            BranchingProcess(NegBin(2.5, 0.16), LogNormal(1.6, 0.5))
        )
        # A finite population reshapes it, however the window is set up.
        @test !EpiBranch.offspring_law_unchanged(
            BranchingProcess(Poisson(2.0), Exponential(5.0); population_size = 1000)
        )
        # A window with `until` reshapes it even over an unlimited population.
        @test !EpiBranch.offspring_law_unchanged(
            BranchingProcess(Infectiousness(Poisson(2.0); until = (:recovered,)))
        )
        # Attributes default to leaving it unchanged, since they have no
        # general mechanism to affect it; the built-in progression
        # transitions each declare the same, having checked they touch
        # neither susceptibility nor infectiousness.
        @test EpiBranch.offspring_law_unchanged(NoAttributes())
        @test EpiBranch.offspring_law_unchanged(Transition(:recovered; delay = 1.0))
        @test EpiBranch.offspring_law_unchanged(
            [NoAttributes(), Transition(:recovered; delay = 1.0)]
        )
        # A custom progression transition that has not declared itself
        # defaults to the conservative `false`: its `resolve_individual!`
        # could set susceptibility or infectiousness directly, the same way
        # a bare attributes closure can.
        @test !EpiBranch.offspring_law_unchanged(_UndeclaredTransition())
    end

    @testset "BranchingProcess with population_size" begin
        model = BranchingProcess(Poisson(2.0), Exponential(5.0); population_size = 1000)
        @test EpiBranch.population_size(model) == 1000
    end

    @testset "BranchingProcess with function generation time" begin
        gt_fn = inc -> truncated(Normal(inc, 2.0), 0.0, Inf)
        model = BranchingProcess(NegBin(2.5, 0.16), gt_fn)
        @test model.infectiousness[1].kernel isa Function
    end

    @testset "scale_distribution" begin
        d = NegBin(2.0, 0.5)
        scaled = scale_distribution(d, 0.5)
        @test mean(scaled) ≈ 1.0 atol = 0.01
        @test scaled.r ≈ 0.5

        d_pois = Poisson(3.0)
        scaled_pois = scale_distribution(d_pois, 0.0)
        @test mean(scaled_pois) ≈ 0.0 atol = 1.0e-10

        # An unsupported family gives a clear ArgumentError, not a MethodError.
        @test_throws ArgumentError scale_distribution(Geometric(0.3), 0.5)
    end
end
