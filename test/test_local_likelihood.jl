# The pairwise likelihood for the people one infection time affects, against
# the difference of two full evaluations.

using Distributions
using StableRNGs

function _local_adjacency(n, m, rng)
    adj = [Int[] for _ in 1:n]
    edges = 0
    while edges < m
        a, b = rand(rng, 1:n), rand(rng, 1:n)
        (a == b || b in adj[a]) && continue
        push!(adj[a], b)
        push!(adj[b], a)
        edges += 1
    end
    return adj
end

# The log-likelihood change from moving person `j`'s infection, infectious and
# removal times by `δ`, by two full evaluations and by the local terms.
function _move_changes(kernel, data, layout, j, δ; kwargs...)
    hosts = pairwise_affected_hosts(layout, j)
    full_before = pairwise_surv_loglik(kernel, data, layout; kwargs...)
    local_before = pairwise_surv_loglik_hosts(kernel, data, layout, hosts; kwargs...)
    data.infection_time[j] += δ
    data.infectious_time[j] += δ
    data.removal_time[j] += δ
    full_after = pairwise_surv_loglik(kernel, data, layout; kwargs...)
    local_after = pairwise_surv_loglik_hosts(kernel, data, layout, hosts; kwargs...)
    data.infection_time[j] -= δ
    data.infectious_time[j] -= δ
    data.removal_time[j] -= δ
    return full_after - full_before, local_after - local_before
end

@testset "pairwise likelihood for the hosts a changed time affects" begin
    adj = _local_adjacency(200, 500, StableRNG(1))
    m = ModelSpec(
        NetworkProcess(adj, Exponential(3.0));
        progression = [
            Transition(:infectious; from = :infection, delay = LogNormal(0.3, 0.3)),
            Transition(:recovered; from = :infectious, delay = 4.0, terminal = true),
        ]
    )
    sim = network_infections(simulate(m; n_initial = 3, rng = StableRNG(2)), m)
    data = NetworkInfections(
        sim.contacts, sim.infection_time, sim.infectious_time, sim.removal_time,
        sim.is_index; community_end = 40.0, host_times = sim.host_times, seeded = sim.seeded
    )
    infected = findall(!isnan, data.infection_time)
    @test length(infected) > 30

    @testset "the local change equals the difference of full evaluations" begin
        for (kernel, kwargs) in (
                (Exponential(3.0), (;)),
                (Exponential(3.0), (; external_hazard = 0.01)),
                (Weibull(1.3, 4.0), (; external_hazard = j -> 0.002 * (1 + j % 3))),
                (Exponential(3.0), (; external_hazard = [0.002 * (1 + j % 3) for j in 1:200])),
                (Exponential(3.0), (; external_hazard = SumHazard(0.005, j -> 0.002 * (1 + j % 3)))),
                (Exponential(3.0), (; external_hazard = SumHazard(0.005, [0.002 * (1 + j % 3) for j in 1:200]))),
            )
            layout = compile_contact_pairs(data; external_hazard = get(kwargs, :external_hazard, 0.0))
            nfinite = 0
            for j in infected[1:2:min(end, 40)], δ in (-0.3, 0.2)
                full, loc = _move_changes(kernel, data, layout, j, δ; kwargs...)
                if isfinite(full)
                    nfinite += 1
                    @test loc ≈ full atol = 1.0e-9
                else
                    @test loc == full
                end
            end
            @test nfinite > 10
        end
    end

    @testset "all hosts sum to the full likelihood and a few hosts to their share" begin
        layout = compile_contact_pairs(data)
        kernel = Exponential(3.0)
        full = pairwise_surv_loglik(kernel, data, layout)
        @test pairwise_surv_loglik_hosts(kernel, data, layout, 1:length(adj)) ≈ full
        by_host = [pairwise_surv_loglik_hosts(kernel, data, layout, [j]) for j in 1:length(adj)]
        @test sum(by_host) ≈ full
    end

    @testset "affected hosts are the person and the susceptibles they could infect" begin
        layout = compile_contact_pairs(data)
        j = infected[5]
        @test pairwise_affected_hosts(layout, j) ==
            unique(vcat(j, layout.sus[layout.infector .== j]))
        @test_throws ArgumentError pairwise_affected_hosts(layout, 0)
    end

    @testset "an impossible infection gives -Inf for its host" begin
        layout = compile_contact_pairs(data)
        j = first(setdiff(infected, findall(data.is_index)))
        t = data.infection_time[j]
        data.infection_time[j] = -1.0
        @test pairwise_surv_loglik_hosts(Exponential(3.0), data, layout, [j]) == -Inf
        data.infection_time[j] = t
    end

    @testset "household layouts" begin
        hm = ModelSpec(
            HouseholdProcess(fill(4, 100), Exponential(4.0));
            progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)]
        )
        hdata = household_infections(simulate(hm; rng = StableRNG(3)), hm)
        layout = compile_contact_pairs(hdata)
        hinf = findall(!isnan, hdata.infection_time)
        for j in hinf[1:2:min(end, 20)]
            full, loc = _move_changes(Exponential(4.0), hdata, layout, j, 0.4)
            isfinite(full) ? (@test loc ≈ full atol = 1.0e-9) : (@test loc == full)
        end
    end

    @testset "a susceptibility effect" begin
        clinical = clinical_presentation(incubation_period = Dirac(0.0))
        ct = ContactTracing(OnSymptomOnset(), 1.0, Dirac(0.0), FlagOnly())
        for rv in (
                RingVaccination(leaky_efficacy = 0.5),
                RingVaccination(all_or_nothing_efficacy = 0.5, leaky_efficacy = 1.0),
            )
            vm = ModelSpec(
                NetworkProcess(adj, Exponential(3.0));
                progression = [Transition(:recovered; delay = 15.0, terminal = true)],
                attributes = clinical, interventions = [ct, rv]
            )
            vdata = network_infections(simulate(vm; n_initial = 3, rng = StableRNG(42)), vm)
            layout = compile_contact_pairs(vdata)
            effect = EpiBranch.vaccine_effect(rv)
            for j in findall(!isnan, vdata.infection_time)[1:3:min(end, 30)]
                full, loc = _move_changes(
                    Exponential(3.0), vdata, layout, j, 0.3; susceptibility = effect
                )
                isfinite(full) ? (@test loc ≈ full atol = 1.0e-9) : (@test loc == full)
            end
        end
    end

    @testset "a mass-action hazard is refused" begin
        layout = compile_contact_pairs(data)
        mass_action = MassActionHazard(; transmission_rate = 0.05, population = Population(200))
        @test_throws ArgumentError pairwise_surv_loglik_hosts(
            Exponential(3.0), data, layout, [1]; external_hazard = mass_action
        )
        @test_throws ArgumentError pairwise_surv_loglik_hosts(
            Exponential(3.0), data, layout, [1]; external_hazard = mass_action + 0.01
        )
    end
end

# The change from `pairwise_surv_loglik_change` against two full evaluations,
# each with a layout built for the data at that point.
function _full_change(kernel, data, j, time, condition_on; kwargs...)
    original = (data.infection_time[j], data.infectious_time[j], data.removal_time[j])
    full() = pairwise_surv_loglik(
        kernel, data, compile_contact_pairs(data; condition_on, kwargs...); kwargs...
    )
    before = full()
    δ = time - original[1]
    data.infection_time[j] = time
    data.infectious_time[j] = original[2] + δ
    data.removal_time[j] = original[3] + δ
    after = full()
    data.infection_time[j], data.infectious_time[j], data.removal_time[j] = original
    return after - before
end

@testset "the change from moving one infection time" begin
    hm = ModelSpec(
        HouseholdProcess(fill(4, 60), Exponential(4.0));
        progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)]
    )
    hdata = household_infections(simulate(hm; rng = StableRNG(3)), hm; community_end = 30.0)
    kernel = Exponential(4.0)
    hinf = findall(!isnan, hdata.infection_time)

    @testset "recruited index cases, with and without a community hazard" begin
        for kwargs in ((;), (; external_hazard = 0.01))
            layout = compile_contact_pairs(hdata; kwargs...)
            saved = copy(hdata.infection_time)
            for j in hinf[1:2:min(end, 30)], δ in (-0.4, 0.3)
                time = hdata.infection_time[j] + δ
                full = _full_change(kernel, hdata, j, time, RecruitedIndex(); kwargs...)
                loc = pairwise_surv_loglik_change(kernel, hdata, layout, j, time; kwargs...)
                isfinite(full) ? (@test loc ≈ full atol = 1.0e-9) : (@test loc == -Inf || loc == Inf)
            end
            @test isequal(hdata.infection_time, saved)
        end
    end

    @testset "a move that reorders infections changes who is conditioned on" begin
        rule = EarliestInfected()
        layout = compile_contact_pairs(hdata; condition_on = rule)
        saved = (copy(hdata.infection_time), copy(hdata.infectious_time), copy(hdata.removal_time))
        nreorder = 0
        for h in unique(hdata.household_of[hinf])
            members = filter(i -> hdata.household_of[i] == h && !isnan(hdata.infection_time[i]), eachindex(hdata.household_of))
            length(members) >= 2 || continue
            order = sort(members; by = i -> hdata.infection_time[i])
            first_case, second = order[1], order[2]
            moves = (
                (second, hdata.infection_time[first_case] - 0.1),
                (first_case, hdata.infection_time[second] + 0.1),
                (second, hdata.infection_time[second] + 0.2),
            )
            for (j, time) in moves
                full = _full_change(kernel, hdata, j, time, rule)
                loc = pairwise_surv_loglik_change(kernel, hdata, layout, j, time; condition_on = rule)
                nreorder += j != first_case || time > hdata.infection_time[second]
                isfinite(full) ? (@test loc ≈ full atol = 1.0e-9) : (@test loc == -Inf || loc == Inf)
            end
        end
        @test nreorder > 10
        @test isequal((hdata.infection_time, hdata.infectious_time, hdata.removal_time), saved)
    end

    @testset "a network" begin
        adj = _local_adjacency(100, 250, StableRNG(1))
        nm = ModelSpec(
            NetworkProcess(adj, Exponential(3.0));
            progression = [Transition(:recovered; from = :infection, delay = 5.0, terminal = true)]
        )
        sim = network_infections(simulate(nm; n_initial = 3, rng = StableRNG(2)), nm)
        ndata = NetworkInfections(
            sim.contacts, sim.infection_time, sim.infectious_time, sim.removal_time,
            sim.is_index; community_end = 40.0, host_times = sim.host_times, seeded = sim.seeded
        )
        layout = compile_contact_pairs(ndata)
        for j in findall(!isnan, ndata.infection_time)[1:3:min(end, 30)]
            time = ndata.infection_time[j] + 0.25
            full = _full_change(Exponential(3.0), ndata, j, time, RecruitedIndex())
            loc = pairwise_surv_loglik_change(Exponential(3.0), ndata, layout, j, time)
            isfinite(full) ? (@test loc ≈ full atol = 1.0e-9) : (@test loc == -Inf || loc == Inf)
        end
    end

    @testset "uninfected people and non-finite times are refused" begin
        layout = compile_contact_pairs(hdata)
        s = first(findall(isnan, hdata.infection_time))
        @test_throws ArgumentError pairwise_surv_loglik_change(kernel, hdata, layout, s, 1.0)
        @test_throws ArgumentError pairwise_surv_loglik_change(kernel, hdata, layout, hinf[1], NaN)
        @test_throws ArgumentError pairwise_surv_loglik_change(kernel, hdata, layout, 0, 1.0)
    end
end
