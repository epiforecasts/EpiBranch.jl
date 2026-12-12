# A household clique lets a susceptible be exposed by the same infector more
# than once, unlike a branching process, where every contact is a unique
# exposure. A leaky vaccine and an all-or-nothing one (`all_or_nothing_efficacy = e`,
# `leaky_efficacy = 1`) should then diverge.
@testset "An all-or-nothing vaccine under repeated household exposure" begin
    clinical = clinical_presentation(incubation_period = Dirac(0.0))
    # Trace and vaccinate as soon as the index case shows symptoms, without
    # quarantining anyone or otherwise shortening the household window, so
    # a vaccinated member goes on meeting its infector for the rest of the
    # infectious period — a fast kernel makes that many repeated exposures.
    ct = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), FlagOnly())
    progression = [Transition(:recovered; delay = 15.0, terminal = true)]

    @testset "No responder is infected once its immunity is in force" begin
        # At an intermediate protection LeakyMode would let repeated exposure
        # through; a responder with `leaky_efficacy = 1` is protected against
        # every exposure after its immunity time, however many there are.
        rv = RingVaccination(all_or_nothing_efficacy = 0.5, leaky_efficacy = 1.0)
        process = HouseholdProcess(fill(6, 100), Exponential(0.05))
        model = ModelSpec(
            process; progression, attributes = clinical,
            interventions = [ct, rv]
        )
        state = simulate(model; rng = StableRNG(11))
        responders = [
            ind
                for ind in individuals(state)
                if is_vaccinated(ind) && vaccine_efficacy(ind) == 1.0
        ]
        @test length(responders) > 50
        @test !any(responders) do ind
            is_infected(ind) && ind.infection_time >= ind.state[:immunity_time]
        end
    end

    @testset "Repeated exposure erodes leaky protection but not all-or-nothing" begin
        function vaccinated_attack_rate(rv, seed)
            process = HouseholdProcess(fill(6, 100), Exponential(0.05))
            model = ModelSpec(
                process; progression, attributes = clinical,
                interventions = [ct, rv]
            )
            state = simulate(model; rng = StableRNG(seed))
            vaccinated = [ind for ind in individuals(state) if is_vaccinated(ind)]
            return count(is_infected, vaccinated), length(vaccinated)
        end
        leaky_infected, leaky_n = vaccinated_attack_rate(RingVaccination(leaky_efficacy = 0.5), 21)
        aon_infected, aon_n = vaccinated_attack_rate(
            RingVaccination(all_or_nothing_efficacy = 0.5, leaky_efficacy = 1.0), 22
        )
        @test leaky_n > 100 && aon_n > 100
        # Leaky blocks each exposure independently at strength 0.5, so with
        # many repeated exposures the attack rate among the vaccinated tends
        # to 1; all-or-nothing protects a responder for good, so it tends to
        # 1 - all_or_nothing_efficacy = 0.5. The two should differ by a wide margin.
        @test leaky_infected / leaky_n > aon_infected / aon_n + 0.3
    end
end
