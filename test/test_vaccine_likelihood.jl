# An infection layer recording each host's immunity time in `host_times`, as a
# companion package's layer read out of a vaccinated outbreak does.
struct _VaxInfections{S, H} <: InfectionLayer
    structure::S
    infection_time::Vector{Float64}
    infectious_time::Vector{Float64}
    removal_time::Vector{Float64}
    is_index::Vector{Bool}
    community_end::Float64
    followup_end::Float64
    host_times::H
end
function _VaxInfections(
        structure, inf, infectious, removal, index, imm;
        community_end = Inf, followup_end = Inf
    )
    return _VaxInfections(
        structure, Float64.(inf), Float64.(infectious), Float64.(removal),
        Vector{Bool}(index), Float64(community_end), Float64(followup_end),
        (; immunity_time = imm)
    )
end
EpiBranch.contact_structure(d::_VaxInfections) = d.structure

# A susceptibility effect written outside the package: from `start` on, a
# fraction `p` of hosts is protected outright and the rest have their hazard
# halved, whatever host times the layer records.
struct _HalfOrNothing
    start::Float64
    p::Float64
end
function EpiBranch.susceptibility_components(e::_HalfOrNothing, host)
    return (
        e.p => EpiBranch.HazardScaling(e.start, 0.0),
        (1 - e.p) => EpiBranch.HazardScaling(e.start, 0.5),
    )
end

@testset "Vaccine risk in the pairwise likelihood" begin
    # household {1, 2}: 1 is the index, infectious from 0 and never removed; 2
    # is the susceptible under test, immune from τ = 1. `Exponential(2.0)` has
    # a constant hazard 1/2, so cumhazard(t) = t/2 and loghazard(t) = -log(2)
    # throughout — simple enough to check by hand.
    k = Exponential(2.0)
    cumh(t) = t / 2
    logh(t) = -log(2)
    τ = 1.0

    data(inf2; followup_end = Inf) = _VaxInfections(
        [1, 1], [0.0, inf2],
        [0.0, isnan(inf2) ? NaN : inf2], [Inf, Inf], [true, false], [Inf, τ];
        followup_end
    )

    @testset "A leaky effect discounts exposure past immunity" begin
        vaccine = VaccineEffect(leaky_efficacy = 0.4)

        # escapes forever, observed to t = 5: unprotected hazard to τ, a 0.6×
        # discount from τ to 5.
        escaped = data(NaN; followup_end = 5.0)
        expected = -(cumh(τ) + 0.6 * (cumh(5.0) - cumh(τ)))
        @test pairwise_surv_loglik(k, escaped; susceptibility = vaccine) ≈ expected

        # infected at t = 3, past τ: the same escape term up to 3, and the
        # event hazard at 3 also discounted by 0.6.
        infected = data(3.0)
        expected_event = -(cumh(τ) + 0.6 * (cumh(3.0) - cumh(τ))) +
            (logh(3.0) + log(0.6))
        @test pairwise_surv_loglik(k, infected; susceptibility = vaccine) ≈ expected_event

        # infected before τ: immunity never comes into play, so the result is
        # exactly the unvaccinated computation.
        early = data(0.5)
        @test pairwise_surv_loglik(k, early; susceptibility = vaccine) ≈
            pairwise_surv_loglik(k, early; susceptibility = nothing)
    end

    @testset "all_or_nothing_efficacy = e with leaky_efficacy = 1 mixes over protected host status" begin
        vaccine = VaccineEffect(all_or_nothing_efficacy = 0.3, leaky_efficacy = 1.0)
        e = 0.3

        # escapes forever: e·(fully protected from τ) + (1-e)·(unprotected).
        escaped = data(NaN; followup_end = 5.0)
        expected = log(e * exp(-cumh(τ)) + (1 - e) * exp(-cumh(5.0)))
        @test pairwise_surv_loglik(k, escaped; susceptibility = vaccine) ≈ expected

        # infected at t = 3, past τ: a protected host cannot be, so only the
        # unprotected branch contributes.
        infected = data(3.0)
        expected_event = log(1 - e) + logh(3.0) - cumh(3.0)
        @test pairwise_surv_loglik(k, infected; susceptibility = vaccine) ≈ expected_event

        # infected before τ: both branches agree, so the mixture collapses to
        # the unvaccinated computation exactly (log(e·L + (1-e)·L) = log(L)).
        early = data(0.5)
        @test pairwise_surv_loglik(k, early; susceptibility = vaccine) ≈
            pairwise_surv_loglik(k, early; susceptibility = nothing)
    end

    @testset "all_or_nothing_efficacy mixes the leaky effect with no protection" begin
        e, r = 0.4, 0.7
        vaccine = VaccineEffect(leaky_efficacy = e, all_or_nothing_efficacy = r)

        escaped = data(NaN; followup_end = 5.0)
        leaky_escape = exp(-(cumh(τ) + (1 - e) * (cumh(5.0) - cumh(τ))))
        expected = log(r * leaky_escape + (1 - r) * exp(-cumh(5.0)))
        @test pairwise_surv_loglik(k, escaped; susceptibility = vaccine) ≈ expected

        infected = data(3.0)
        leaky_event = exp(-(cumh(τ) + (1 - e) * (cumh(3.0) - cumh(τ)))) *
            (1 - e) * exp(logh(3.0))
        plain_event = exp(logh(3.0) - cumh(3.0))
        expected_event = log(r * leaky_event + (1 - r) * plain_event)
        @test pairwise_surv_loglik(k, infected; susceptibility = vaccine) ≈ expected_event

        for p in (e, 1.0), d in (escaped, infected)
            alone = VaccineEffect(leaky_efficacy = p)
            @test pairwise_surv_loglik(
                k, d; susceptibility = VaccineEffect(leaky_efficacy = p, all_or_nothing_efficacy = 1)
            ) ≈ pairwise_surv_loglik(k, d; susceptibility = alone)
            @test pairwise_surv_loglik(
                k, d; susceptibility = VaccineEffect(leaky_efficacy = p, all_or_nothing_efficacy = 0)
            ) ≈ pairwise_surv_loglik(k, d; susceptibility = nothing)
        end

        # Fully protected hosts: protected with probability r, unprotected
        # otherwise.
        aon = VaccineEffect(leaky_efficacy = 1.0, all_or_nothing_efficacy = r)
        @test pairwise_surv_loglik(k, escaped; susceptibility = aon) ≈
            log(r * exp(-cumh(τ)) + (1 - r) * exp(-cumh(5.0)))

        waning = dt -> exp(-dt / 3)
        waned = VaccineEffect(leaky_efficacy = e, leaky_waning = waning, all_or_nothing_efficacy = r)
        leaky = VaccineEffect(leaky_efficacy = e, leaky_waning = waning)
        leaky_ll = pairwise_surv_loglik(k, escaped; susceptibility = leaky)
        expected_waned = log(r * exp(leaky_ll) + (1 - r) * exp(-cumh(5.0)))
        @test pairwise_surv_loglik(k, escaped; susceptibility = waned) ≈ expected_waned
    end

    @testset "unvaccinated hosts are untouched by a shared vaccine effect" begin
        # host 2 has no immunity time (Inf): evaluating it under a vaccine
        # effect must not change its contribution, whatever the response.
        unvacc = _VaxInfections(
            [1, 1], [0.0, 2.0], [0.0, 2.0], [Inf, Inf],
            [true, false], [Inf, Inf]
        )
        for vaccine in (
                VaccineEffect(leaky_efficacy = 0.5),
                VaccineEffect(leaky_efficacy = 1.0, all_or_nothing_efficacy = 0.5),
            )
            @test pairwise_surv_loglik(k, unvacc; susceptibility = vaccine) ≈
                pairwise_surv_loglik(k, unvacc; susceptibility = nothing)
        end
    end

    @testset "waning scales the discount continuously" begin
        escaped = data(NaN; followup_end = 5.0)

        # a waning function that never decays reproduces the constant-discount
        # closed form exactly.
        flat = VaccineEffect(leaky_efficacy = 0.4, leaky_waning = dt -> 1.0)
        flat_ll = pairwise_surv_loglik(k, escaped; susceptibility = flat)
        no_waning = VaccineEffect(leaky_efficacy = 0.4)
        @test flat_ll ≈ pairwise_surv_loglik(k, escaped; susceptibility = no_waning)

        # an exponentially decaying dose, checked against the same integral
        # computed directly with the quadrature the package uses internally.
        decay = dt -> exp(-dt / 2)
        waned = VaccineEffect(leaky_efficacy = 0.4, leaky_waning = decay)
        discounted, _ = EpiBranch.quadgk(
            s -> 0.5 * (1 - 0.4 * decay(s - τ)), τ, 5.0
        )
        expected = -(cumh(τ) + discounted)
        @test pairwise_surv_loglik(k, escaped; susceptibility = waned) ≈ expected rtol = 1.0e-6

        # infected past τ: the event hazard picks up the retained fraction at
        # that exposure.
        infected = data(3.0)
        expected_event = -(
            cumh(τ) + first(
                EpiBranch.quadgk(
                    s -> 0.5 * (1 - 0.4 * decay(s - τ)), τ, 3.0
                )
            )
        ) +
            (logh(3.0) + log1p(-0.4 * decay(3.0 - τ)))
        @test pairwise_surv_loglik(k, infected; susceptibility = waned) ≈ expected_event rtol = 1.0e-6

        # a calendar schedule halving the rate from day 3 multiplies the waning
        # discount under the same integral.
        calendar = PairKernel(ctx -> k; calendar = Steps([3.0], [1.0, 0.5]))
        m(s) = s < 3.0 ? 1.0 : 0.5
        on_calendar, _ = EpiBranch.quadgk(
            s -> 0.5 * m(s) * (s < τ ? 1.0 : 1 - 0.4 * decay(s - τ)), 0.0, τ, 3.0, 5.0
        )
        @test pairwise_surv_loglik(calendar, escaped; susceptibility = waned) ≈
            -on_calendar rtol = 1.0e-6
    end

    @testset "differentiable in protection" begin
        escaped = data(NaN; followup_end = 5.0)
        for build in (
                θ -> VaccineEffect(leaky_efficacy = θ),
                θ -> VaccineEffect(leaky_efficacy = 1.0, all_or_nothing_efficacy = θ),
            )
            f(θ) = pairwise_surv_loglik(k, escaped; susceptibility = build(θ[1]))
            fd = ForwardDiff.gradient(f, [0.4])
            step = 1.0e-6
            numeric = (f([0.4 + step]) - f([0.4 - step])) / 2step
            @test only(fd) ≈ numeric rtol = 1.0e-4
        end
    end

    @testset "differentiable in protection and response at the ends of their range" begin
        # A gradient-based fit can start from no effect or a perfect vaccine,
        # so the derivative must hold at 0 and 1 as well as inside.
        for case in (data(NaN; followup_end = 5.0), data(3.0)),
                build in (
                    θ -> VaccineEffect(leaky_efficacy = θ),
                    θ -> VaccineEffect(leaky_efficacy = 1.0, all_or_nothing_efficacy = θ),
                    θ -> VaccineEffect(leaky_efficacy = 0.6, all_or_nothing_efficacy = θ),
                ),
                e in (0.0, 1.0)

            f(θ) = pairwise_surv_loglik(k, case; susceptibility = build(θ[1]))
            isfinite(f([e])) || continue
            step = 1.0e-6
            inner = e == 0.0 ? e + step : e - step
            numeric = (f([inner]) - f([e])) / (inner - e)
            @test only(ForwardDiff.gradient(f, [e])) ≈ numeric rtol = 1.0e-3 atol = 1.0e-5
        end
    end

    @testset "a protection above 1 is rejected under AD as well" begin
        escaped = data(NaN; followup_end = 5.0)
        f(θ) = pairwise_surv_loglik(
            k, escaped;
            susceptibility = VaccineEffect(leaky_efficacy = θ[1])
        )
        @test_throws ArgumentError f([1.5])
        @test_throws ArgumentError ForwardDiff.gradient(f, [1.5])
        for vaccine in (
                VaccineEffect(leaky_efficacy = 1.5, leaky_waning = dt -> 1.0),
                VaccineEffect(leaky_efficacy = -0.5),
            )
            @test_throws ArgumentError pairwise_surv_loglik(
                k, escaped; susceptibility = vaccine
            )
        end
        waned(θ) = pairwise_surv_loglik(
            k, escaped;
            susceptibility = VaccineEffect(
                leaky_efficacy = θ[1], leaky_waning = dt -> 1.0
            )
        )
        @test_throws ArgumentError ForwardDiff.gradient(waned, [1.5])

        # A waning function that returns more than the protection it scales
        # drives the factor below zero after the immunity time.
        overshoot = VaccineEffect(leaky_efficacy = 0.5, leaky_waning = dt -> 3.0)
        for case in (escaped, data(3.0))
            @test_throws ArgumentError pairwise_surv_loglik(
                k, case; susceptibility = overshoot
            )
        end
    end

    @testset "a waning effect on a window that closes before immunity" begin
        # The infector is removed on day 2 and the susceptible is immune from
        # day 5, so the effect never applies to that pair.
        early = _VaxInfections(
            [1, 1], [0.0, NaN], [0.0, NaN], [2.0, Inf], [true, false], [Inf, 5.0];
            followup_end = 8.0
        )
        waned = VaccineEffect(leaky_efficacy = 0.4, leaky_waning = dt -> exp(-dt))
        @test pairwise_surv_loglik(k, early; susceptibility = waned) ≈
            pairwise_surv_loglik(k, early)
    end

    @testset "a waning effect on a bounded contact interval past its support" begin
        # Follow-up runs past the end of the kernel's support, where the
        # cumulative hazard is infinite and escape is impossible.
        bounded = Uniform(0.0, 4.0)
        waned = VaccineEffect(leaky_efficacy = 0.5, leaky_waning = dt -> exp(-dt))
        escaped = data(NaN; followup_end = 6.0)
        @test pairwise_surv_loglik(bounded, escaped; susceptibility = waned) == -Inf
        calendar = PairKernel(ctx -> bounded; calendar = Steps([2.0], [1.0, 0.5]))
        @test pairwise_surv_loglik(calendar, escaped; susceptibility = waned) == -Inf
        # Within the support the waning integral is finite.
        inside = data(NaN; followup_end = 3.0)
        @test isfinite(pairwise_surv_loglik(bounded, inside; susceptibility = waned))
        @test isfinite(pairwise_surv_loglik(calendar, inside; susceptibility = waned))
    end

    @testset "a function of the person has no law to integrate" begin
        for effect in (
                VaccineEffect(leaky_efficacy = (rng, ind) -> 0.5),
                VaccineEffect(leaky_efficacy = 0.5, all_or_nothing_duration = (rng, ind) -> 3.0),
            )
            err = try
                pairwise_surv_loglik(
                    k, data(NaN; followup_end = 5.0); susceptibility = effect
                )
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("Distribution", err.msg)
        end
    end

    @testset "a continuous leaky_efficacy is integrated over its law" begin
        escaped = data(NaN; followup_end = 5.0)
        infected = data(3.0)
        # The protection `1 - x` with `x ~ Beta(0.27, 0.49)` is `Beta(0.49, 0.27)`.
        for law in (Beta(2.0, 3.0), Beta(0.49, 0.27))
            vaccine = VaccineEffect(leaky_efficacy = law)
            escape(x) = exp(-(cumh(τ) + (1 - x) * (cumh(5.0) - cumh(τ))))
            value, _ = EpiBranch.quadgk(x -> pdf(law, x) * escape(x), 0.0, 1.0)
            @test pairwise_surv_loglik(k, escaped; susceptibility = vaccine) ≈
                log(value) rtol = 1.0e-5

            event(x) = exp(-(cumh(τ) + (1 - x) * (cumh(3.0) - cumh(τ)))) *
                (1 - x) * exp(logh(3.0))
            value, _ = EpiBranch.quadgk(x -> pdf(law, x) * event(x), 0.0, 1.0)
            @test pairwise_surv_loglik(k, infected; susceptibility = vaccine) ≈
                log(value) rtol = 1.0e-5
        end

        # A Beta law shrinking to a point gives the fixed value.
        point = VaccineEffect(leaky_efficacy = Beta(4000.0, 6000.0))
        fixed = VaccineEffect(leaky_efficacy = 0.4)
        @test pairwise_surv_loglik(k, escaped; susceptibility = point) ≈
            pairwise_surv_loglik(k, escaped; susceptibility = fixed) rtol = 1.0e-3

        # The derivative with respect to a parameter of the law.
        f(θ) = pairwise_surv_loglik(
            k, infected; susceptibility = VaccineEffect(leaky_efficacy = Beta(θ[1], 3.0))
        )
        fd = ForwardDiff.gradient(f, [2.0])
        step = 1.0e-5
        @test only(fd) ≈ (f([2.0 + step]) - f([2.0 - step])) / 2step rtol = 1.0e-4

        # It composes with the share of people the vaccine protects.
        r = 0.7
        both = VaccineEffect(leaky_efficacy = Beta(2.0, 3.0), all_or_nothing_efficacy = r)
        alone = VaccineEffect(leaky_efficacy = Beta(2.0, 3.0))
        @test pairwise_surv_loglik(k, escaped; susceptibility = both) ≈
            log(
            r * exp(pairwise_surv_loglik(k, escaped; susceptibility = alone)) +
                (1 - r) * exp(-cumh(5.0))
        )
    end

    @testset "a discrete leaky_efficacy is a finite sum" begin
        law = DiscreteNonParametric([0.2, 0.6], [0.3, 0.7])
        vaccine = VaccineEffect(leaky_efficacy = law)
        escaped = data(NaN; followup_end = 5.0)
        infected = data(3.0)
        for (d, t) in ((escaped, 5.0), (infected, 3.0))
            single(x) = pairwise_surv_loglik(
                k, d; susceptibility = VaccineEffect(leaky_efficacy = x)
            )
            @test pairwise_surv_loglik(k, d; susceptibility = vaccine) ≈
                log(0.3 * exp(single(0.2)) + 0.7 * exp(single(0.6)))
        end
        @test_throws ArgumentError pairwise_surv_loglik(
            k, escaped; susceptibility = VaccineEffect(leaky_efficacy = Poisson(1.0))
        )
        @test_throws ArgumentError pairwise_surv_loglik(
            k, escaped; susceptibility = VaccineEffect(leaky_efficacy = Normal(0.5, 0.1))
        )
    end

    @testset "all_or_nothing_duration ends the protection" begin
        escaped = data(NaN; followup_end = 5.0)
        infected = data(3.0)

        # Full protection that lasts an exponential time, against its closed form:
        # the hazard is blocked from τ to τ + D and back to 1/2 after.
        mean_duration = 2.5
        λ = 1 / mean_duration
        vaccine = VaccineEffect(
            leaky_efficacy = 1.0, all_or_nothing_duration = Exponential(mean_duration)
        )
        horizon = 5.0 - τ
        closed = exp(-cumh(τ)) * (
            exp(-λ * horizon) +
                λ * exp(-horizon / 2) * expm1((1 / 2 - λ) * horizon) / (1 / 2 - λ)
        )
        @test pairwise_surv_loglik(k, escaped; susceptibility = vaccine) ≈ log(closed)

        # A person infected at 3 cannot have been blocked then, so the protection
        # had ended by then: D < 3 - τ, and the infection hazard is unblocked.
        ended = 3.0 - τ
        closed_event = exp(logh(3.0)) * exp(-cumh(τ)) * λ *
            EpiBranch.quadgk(d -> exp(-λ * d) * exp(-(ended - d) / 2), 0.0, ended)[1]
        @test pairwise_surv_loglik(k, infected; susceptibility = vaccine) ≈ log(closed_event)

        # A duration of Inf and a point mass beyond follow-up leave the effect as is.
        forever = VaccineEffect(leaky_efficacy = 0.4)
        for duration in (Inf, 1.0e6, Dirac(1.0e6))
            ongoing = VaccineEffect(leaky_efficacy = 0.4, all_or_nothing_duration = duration)
            @test pairwise_surv_loglik(k, escaped; susceptibility = ongoing) ≈
                pairwise_surv_loglik(k, escaped; susceptibility = forever)
        end

        # A duration of 0 is no protection.
        none = VaccineEffect(leaky_efficacy = 0.4, all_or_nothing_duration = 0.0)
        @test pairwise_surv_loglik(k, escaped; susceptibility = none) ≈
            pairwise_surv_loglik(k, escaped)

        # A discrete duration is a finite sum.
        law = DiscreteNonParametric([1.0, 10.0], [0.4, 0.6])
        mixed = VaccineEffect(leaky_efficacy = 0.4, all_or_nothing_duration = law)
        single(duration) = pairwise_surv_loglik(
            k, escaped;
            susceptibility = VaccineEffect(
                leaky_efficacy = 0.4, all_or_nothing_duration = duration
            )
        )
        @test pairwise_surv_loglik(k, escaped; susceptibility = mixed) ≈
            log(0.4 * exp(single(1.0)) + 0.6 * exp(single(10.0)))

        # It is differentiable in a parameter of the law.
        f(θ) = pairwise_surv_loglik(
            k, escaped;
            susceptibility = VaccineEffect(
                leaky_efficacy = 0.8, all_or_nothing_duration = Exponential(θ[1])
            )
        )
        step = 1.0e-5
        @test only(ForwardDiff.gradient(f, [2.5])) ≈
            (f([2.5 + step]) - f([2.5 - step])) / 2step rtol = 1.0e-4

        @test_throws ArgumentError VaccineEffect(
            leaky_efficacy = 0.4, all_or_nothing_duration = -1.0
        )
        @test_throws ArgumentError VaccineEffect(
            leaky_efficacy = 0.4, all_or_nothing_duration = Normal(5.0, 1.0)
        )
    end

    @testset "leaky_waning and all_or_nothing_duration together" begin
        escaped = data(NaN; followup_end = 5.0)
        infected = data(3.0)
        decay = dt -> exp(-dt / 2)
        x = 0.8
        mean_duration = 2.0
        λ = 1 / mean_duration
        vaccine = VaccineEffect(
            leaky_efficacy = x, leaky_waning = decay,
            all_or_nothing_duration = Exponential(mean_duration)
        )
        # Protection `x * decay` until τ + D, none after.
        function escape(d)
            stop = min(d, 5.0 - τ)
            protected, _ = EpiBranch.quadgk(s -> 0.5 * (1 - x * decay(s)), 0.0, stop)
            return exp(-(cumh(τ) + protected + (5.0 - τ - stop) / 2))
        end
        parts, _ = EpiBranch.quadgk(d -> λ * exp(-λ * d) * escape(d), 0.0, 5.0 - τ)
        expected = log(parts + exp(-λ * (5.0 - τ)) * escape(5.0 - τ))
        @test pairwise_surv_loglik(k, escaped; susceptibility = vaccine) ≈ expected rtol = 1.0e-6

        # Infected at 3: the hazard then is `x * decay` while protected.
        gap = 3.0 - τ
        function event(stop, factor)
            protected, _ = EpiBranch.quadgk(s -> 0.5 * (1 - x * decay(s)), 0.0, stop)
            return exp(-(cumh(τ) + protected + (gap - stop) / 2)) * factor * exp(logh(3.0))
        end
        parts, _ = EpiBranch.quadgk(d -> λ * exp(-λ * d) * event(d, 1.0), 0.0, gap)
        expected_event = log(parts + exp(-λ * gap) * event(gap, 1 - x * decay(gap)))
        @test pairwise_surv_loglik(k, infected; susceptibility = vaccine) ≈
            expected_event rtol = 1.0e-6

        # A duration alone, waning alone and neither are the nested cases.
        @test pairwise_surv_loglik(
            k, escaped;
            susceptibility = VaccineEffect(
                leaky_efficacy = x, leaky_waning = decay, all_or_nothing_duration = 1.0e6
            )
        ) ≈ pairwise_surv_loglik(
            k, escaped; susceptibility = VaccineEffect(leaky_efficacy = x, leaky_waning = decay)
        )
    end

    @testset "a custom titre effect reaches the likelihood" begin
        effect = _TitreEffect(LogNormal(0.0, 0.5), 4.0, 1.5)
        peaks = effect.peak
        protection(peak, dt) = _titre_protection(effect, peak, dt)
        # Independent reference: the mixture over the law of the peak, by
        # quadrature, of the likelihood of a person with that peak.
        hazard(s) = exp(logh(s))
        function escape(peak, stop)
            blocked, _ = EpiBranch.quadgk(s -> hazard(s) * (1 - protection(peak, s - τ)), τ, stop)
            return exp(-(cumh(τ) + blocked))
        end
        over_peaks(f) = EpiBranch.quadgk(x -> pdf(peaks, x) * f(x), 0.0, Inf)[1]

        escaped = data(NaN; followup_end = 8.0)
        expected = log(over_peaks(x -> escape(x, 8.0)))
        @test pairwise_surv_loglik(k, escaped; susceptibility = effect) ≈ expected rtol = 1.0e-3
        mv = MassVaccination(effect = effect, eligibility_time = 0.0)
        @test pairwise_surv_loglik(k, escaped; susceptibility = [mv]) ≈
            pairwise_surv_loglik(k, escaped; susceptibility = effect)

        # Infected on day 6: the hazard is the part the titre leaves open.
        infected = data(6.0)
        expected_event = log(
            over_peaks(x -> escape(x, 6.0) * hazard(6.0) * (1 - protection(x, 6.0 - τ)))
        )
        @test pairwise_surv_loglik(k, infected; susceptibility = effect) ≈
            expected_event rtol = 1.0e-3

        # Protection declines as the titre falls from the peak.
        @test protection(5.0, 0.0) > protection(5.0, 12.0)
    end

    @testset "a host without a recorded immunity time is unvaccinated" begin
        missing_imm = _VaxInfections(
            [1, 1], [0.0, 2.0], [0.0, 2.0], [Inf, Inf],
            [true, false], [missing, missing]
        )
        vaccine = VaccineEffect(leaky_efficacy = 0.5)
        @test pairwise_surv_loglik(k, missing_imm; susceptibility = vaccine) ≈
            pairwise_surv_loglik(k, missing_imm)
    end

    @testset "differentiable in protection for an infected host" begin
        infected = data(3.0)
        for build in (
                θ -> VaccineEffect(leaky_efficacy = θ),
                θ -> VaccineEffect(leaky_efficacy = 1.0, all_or_nothing_efficacy = θ),
            )
            f(θ) = pairwise_surv_loglik(k, infected; susceptibility = build(θ[1]))
            fd = ForwardDiff.gradient(f, [0.4])
            step = 1.0e-6
            numeric = (f([0.4 + step]) - f([0.4 - step])) / 2step
            @test only(fd) ≈ numeric rtol = 1.0e-4
        end
    end

    @testset "a model's interventions evaluate as their vaccination's effect" begin
        mv = MassVaccination(leaky_efficacy = 0.4, eligibility_time = 0.0)
        interventions = [Isolation(delay = 1.0, duration = Inf), mv]
        for d in (data(NaN; followup_end = 5.0), data(3.0))
            @test pairwise_surv_loglik(k, d; susceptibility = interventions) ≈
                pairwise_surv_loglik(k, d; susceptibility = EpiBranch.vaccine_effect(mv))
        end
    end

    @testset "a user-defined effect reaches the likelihood" begin
        effect = _HalfOrNothing(τ, 0.3)
        escaped = data(NaN; followup_end = 5.0)
        expected = log(
            0.3 * exp(-cumh(τ)) +
                0.7 * exp(-(cumh(τ) + 0.5 * (cumh(5.0) - cumh(τ))))
        )
        @test pairwise_surv_loglik(k, escaped; susceptibility = effect) ≈ expected

        # infected past `start`: only the halved component can be
        infected = data(3.0)
        expected_event = log(0.7) - (cumh(τ) + 0.5 * (cumh(3.0) - cumh(τ))) +
            logh(3.0) + log(0.5)
        @test pairwise_surv_loglik(k, infected; susceptibility = effect) ≈ expected_event

        # the per-component breakdown sums to the total
        layout = compile_contact_pairs(infected)
        @test sum(
            pairwise_surv_loglik_by_component(k, infected, layout; susceptibility = effect)
        ) ≈ pairwise_surv_loglik(k, infected, layout; susceptibility = effect)
    end

    # The infector's side: host 1 is vaccinated, immune from `τi`, so every
    # hazard it exerts is scaled from then on. Host 2 is the susceptible, immune
    # from `τs` (`Inf` for none).
    @testset "an effect on infectiousness scales the infector's hazard" begin
        both_data(inf2; τi, τs = Inf, followup_end = Inf) = _VaxInfections(
            [1, 1], [0.0, inf2], [0.0, isnan(inf2) ? NaN : inf2], [Inf, Inf],
            [true, false], [τi, τs]; followup_end
        )
        x = 0.7
        escaped = both_data(NaN; τi = 1.0, followup_end = 5.0)
        infected = both_data(3.0; τi = 1.0)

        @testset "alone" begin
            vaccine = VaccineEffect(leaky_efficacy = 0.0, infectiousness_efficacy = x)
            @test pairwise_surv_loglik(k, escaped; susceptibility = vaccine) ≈
                -(cumh(1.0) + (1 - x) * (cumh(5.0) - cumh(1.0)))
            @test pairwise_surv_loglik(k, infected; susceptibility = vaccine) ≈
                -(cumh(1.0) + (1 - x) * (cumh(3.0) - cumh(1.0))) + logh(3.0) + log(1 - x)
            # An infection before the infector's immunity is untouched.
            early = both_data(0.5; τi = 1.0)
            @test pairwise_surv_loglik(k, early; susceptibility = vaccine) ≈
                pairwise_surv_loglik(k, early)
            # With no immunity time recorded for the infector, nothing changes.
            unrecorded = both_data(3.0; τi = Inf)
            @test pairwise_surv_loglik(k, unrecorded; susceptibility = vaccine) ≈
                pairwise_surv_loglik(k, unrecorded)
            # A perfect block makes an infection past immunity impossible.
            perfect = VaccineEffect(leaky_efficacy = 0.0, infectiousness_efficacy = 1.0)
            @test pairwise_surv_loglik(k, infected; susceptibility = perfect) == -Inf
            @test pairwise_surv_loglik(k, escaped; susceptibility = perfect) ≈ -cumh(1.0)
        end

        @testset "together with the effect on infection" begin
            # The susceptible is immune from 1 and the infector from 2: the
            # hazard is scaled by 1 - s from 1, and by (1 - s)(1 - x) from 2.
            s_eff = 0.4
            vaccine = VaccineEffect(leaky_efficacy = s_eff, infectiousness_efficacy = x)
            both_escaped = both_data(NaN; τi = 2.0, τs = 1.0, followup_end = 5.0)
            @test pairwise_surv_loglik(k, both_escaped; susceptibility = vaccine) ≈
                -(
                cumh(1.0) + (1 - s_eff) * (cumh(2.0) - cumh(1.0)) +
                    (1 - s_eff) * (1 - x) * (cumh(5.0) - cumh(2.0))
            )
            both_infected = both_data(3.0; τi = 2.0, τs = 1.0)
            @test pairwise_surv_loglik(k, both_infected; susceptibility = vaccine) ≈
                -(
                cumh(1.0) + (1 - s_eff) * (cumh(2.0) - cumh(1.0)) +
                    (1 - s_eff) * (1 - x) * (cumh(3.0) - cumh(2.0))
            ) + logh(3.0) + log((1 - s_eff) * (1 - x))
            # Each alone gives the other's factor back.
            @test pairwise_surv_loglik(
                k, both_escaped;
                susceptibility = VaccineEffect(leaky_efficacy = s_eff)
            ) ≈ -(cumh(1.0) + (1 - s_eff) * (cumh(5.0) - cumh(1.0)))
        end

        @testset "with waning and a duration" begin
            wane(dt) = exp(-dt / 4)
            waned = VaccineEffect(
                leaky_efficacy = 0.0, infectiousness_efficacy = x, leaky_waning = wane
            )
            # The hazard is 1/2 (1 - x wane(t - 1)) from 1.
            reference = -(
                cumh(1.0) + EpiBranch.quadgk(t -> 0.5 * (1 - x * wane(t - 1.0)), 1.0, 5.0)[1]
            )
            @test pairwise_surv_loglik(k, escaped; susceptibility = waned) ≈ reference rtol = 1.0e-6
            @test pairwise_surv_loglik(k, infected; susceptibility = waned) ≈
                -(cumh(1.0) + EpiBranch.quadgk(t -> 0.5 * (1 - x * wane(t - 1.0)), 1.0, 3.0)[1]) +
                logh(3.0) + log(1 - x * wane(2.0)) rtol = 1.0e-6

            # all_or_nothing_duration does not end it.
            ending = VaccineEffect(
                leaky_efficacy = 0.0, infectiousness_efficacy = x,
                all_or_nothing_duration = 2.0
            )
            @test pairwise_surv_loglik(k, escaped; susceptibility = ending) ≈
                pairwise_surv_loglik(
                k, escaped;
                susceptibility = VaccineEffect(leaky_efficacy = 0.0, infectiousness_efficacy = x)
            )
        end

        @testset "an all-or-nothing share does not change it" begin
            # Every vaccinated infector's hazard is scaled, protected or not, so
            # the reference is the same as with all_or_nothing_efficacy = 1.
            vaccine = VaccineEffect(
                leaky_efficacy = 0.0, infectiousness_efficacy = x,
                all_or_nothing_efficacy = 0.5, all_or_nothing_duration = Exponential(3.0)
            )
            @test pairwise_surv_loglik(k, escaped; susceptibility = vaccine) ≈
                -(cumh(1.0) + (1 - x) * (cumh(5.0) - cumh(1.0)))
            @test pairwise_surv_loglik(k, infected; susceptibility = vaccine) ≈
                -(cumh(1.0) + (1 - x) * (cumh(3.0) - cumh(1.0))) + logh(3.0) + log(1 - x)
        end

        @testset "differentiable in the efficacy" begin
            for d in (escaped, infected)
                f(θ) = pairwise_surv_loglik(
                    k, d;
                    susceptibility = VaccineEffect(leaky_efficacy = 0.2, infectiousness_efficacy = θ[1])
                )
                fd = ForwardDiff.gradient(f, [x])
                step = 1.0e-6
                numeric = (f([x + step]) - f([x - step])) / 2step
                @test only(fd) ≈ numeric rtol = 1.0e-4
            end
        end

        @testset "the hosts and change evaluators agree with the total" begin
            vaccine = VaccineEffect(leaky_efficacy = 0.3, infectiousness_efficacy = x)
            layout = compile_contact_pairs(infected)
            total = pairwise_surv_loglik(k, infected, layout; susceptibility = vaccine)
            @test pairwise_surv_loglik_hosts(k, infected, layout, [1, 2]; susceptibility = vaccine) ≈ total
            @test sum(
                pairwise_surv_loglik_by_component(k, infected, layout; susceptibility = vaccine)
            ) ≈ total
        end

        @testset "what cannot be summed over one susceptible at a time is refused" begin
            for vaccine in (
                    VaccineEffect(leaky_efficacy = 0.0, infectiousness_efficacy = Beta(2, 2)),
                    VaccineEffect(
                        leaky_efficacy = 0.0, infectiousness_efficacy = (rng, ind) -> 0.5
                    ),
                )
                err = try
                    pairwise_surv_loglik(k, infected; susceptibility = vaccine)
                catch e
                    e
                end
                @test err isa ArgumentError
                @test occursin("infectiousness_efficacy", err.msg)
            end
            # An all-or-nothing share is still fine for the susceptible side alone.
            @test isfinite(
                pairwise_surv_loglik(
                    k, escaped;
                    susceptibility = VaccineEffect(leaky_efficacy = 0.5, all_or_nothing_efficacy = 0.5)
                )
            )
        end

        @testset "an effect of one's own that blocks onward transmission must declare how" begin
            struct _OnwardOnly <: AbstractVaccineEffect end
            EpiBranch.draw_protection(::_OnwardOnly, rng, ind) = 0.5
            EpiBranch.blocked_probability(::_OnwardOnly, draw, dt) = 0.0
            EpiBranch.blocked_onward_probability(::_OnwardOnly, draw, dt) = draw
            host = EpiBranch.LayerHost(1, 0.0, (; immunity_time = 1.0))
            err = try
                EpiBranch.infectiousness_scaling(_OnwardOnly(), host)
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("infectiousness_scaling", err.msg)
            # An effect that leaves infectiousness alone needs no method.
            @test EpiBranch.infectiousness_scaling(_HalfOrNothing(1.0, 0.3), host) === nothing
            @test EpiBranch.infectiousness_scaling(_TitreEffect(LogNormal(0.0, 0.5), 5.0, 1.0), host) === nothing
        end
    end

    @testset "per-component breakdown under a vaccine" begin
        # two households, one with a vaccinated susceptible
        two = _VaxInfections(
            [1, 1, 2, 2], [0.0, 3.0, 0.0, 2.0], [0.0, 3.0, 0.0, 2.0],
            [Inf, Inf, 4.0, Inf], [true, false, true, false], [Inf, τ, Inf, Inf];
            followup_end = 6.0
        )
        for vaccine in (
                VaccineEffect(leaky_efficacy = 0.4),
                VaccineEffect(leaky_efficacy = 1.0, all_or_nothing_efficacy = 0.4),
            )
            parts = pairwise_surv_loglik_by_component(k, two; susceptibility = vaccine)
            @test length(parts) == 2
            @test sum(parts) ≈ pairwise_surv_loglik(k, two; susceptibility = vaccine)
            @test parts[2] ≈ pairwise_surv_loglik_by_component(k, two)[2]
        end
    end
end

@testset "waning vaccine with an open-ended hazard of finite total" begin
    sir(ip) = [Transition(:recovered; from = :infection, delay = ip, terminal = true)]
    mk(; kw...) = ModelSpec(
        HomogeneousProcess(; transmission_rate = 3.0, population_size = 25, kw...);
        progression = sir(Exponential(1.0)),
        interventions = [
            MassVaccination(
            leaky_efficacy = 0.8, leaky_waning = dt -> exp(-dt / 2),
            eligibility_time = 0.0, coverage = 0.5
        ),
        ]
    )
    m = mk()
    d = mass_action_infections(simulate(m; rng = Xoshiro(1), n_initial = 1), m)
    ll = loglikelihood(d, m)
    @test isfinite(ll)
    @test ll ≈ loglikelihood(d, mk(; calendar = Steps([1.0e4], [1.0, 1.0]))) atol = 0.05

    # The cumulative hazard of an open-ended profile under a waning effect
    # matches direct integration of its hazard.
    k = ProfileKernel(0.6, Gamma(3.0, 1.0))
    mod = EpiBranch.HazardScaling(0.0, dt -> 0.2 + 0.8 * exp(-dt / 2), Inf)
    direct = first(
        EpiBranch.quadgk(
            s -> EpiBranch.hazard(k, s) * (0.2 + 0.8 * exp(-s / 2)), 0.0, Inf
        )
    )
    @test EpiBranch._scaled_cumhazard(mod, k, 0.0, Inf) ≈ direct
end
