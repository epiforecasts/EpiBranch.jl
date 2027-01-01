using ForwardDiff
using DataFrames
using DifferentiationInterface: DifferentiationInterface
using ADTypes: AutoMooncake
import Mooncake

struct ContextRule{T}
    slope::T
end
function (rule::ContextRule)(context::PairContext)
    return Exponential(exp(rule.slope * context.infector_infection_time))
end

struct ContextInfections{T} <: InfectionLayer
    infection_time::Vector{T}
    infectious_time::Vector{T}
    removal_time::Vector{T}
    is_index::Vector{Bool}
    community_end::Float64
end
EpiBranch.contact_structure(::ContextInfections) = [[2], [1]]
function context_data(t)
    return ContextInfections(
        [t, oftype(t, 4)], [t + 1, oftype(t, 5)],
        [t + 6, oftype(t, 10)], [true, false], 0.0
    )
end

@testset "Contextual pair kernels" begin
    distribution = Exponential(2.0)
    @test EpiBranch.pair_kernel(distribution, 1, 2, 3.0) === distribution
    @test mean(EpiBranch.pair_kernel((i, j) -> Exponential(i + j), 1, 2, NaN)) == 3.0
    rule = PairKernel(ContextRule(0.2))
    @test mean(EpiBranch.pair_kernel(rule, 1, 2, 3.0)) ≈ exp(0.6)
    @test isbitstype(typeof(PairContext(1, 2, 3.0)))
    rows = PairwiseSurvivalData([2], [0.0], [1.0], [true])
    @test_throws ArgumentError pairwise_surv_loglik(rule, rows)

    covariates = [0.5, 1.5]
    data = context_data(2.0)
    layout = compile_contact_pairs(data)
    kernel(a, b) = PairKernel(
        context -> Exponential(
            exp(
                a + b * context.infector_infection_time +
                    0.1 * covariates[context.susceptible]
            )
        )
    )
    expected(a, b, t) = -(a + b * t + 0.15) - (3 - t) * exp(-(a + b * t + 0.15))
    for t in (1.8, 2.0, 2.2)
        current = context_data(t)
        @test pairwise_surv_loglik(kernel(0.3, 0.2), current, layout) ≈
            expected(0.3, 0.2, t)
        @test pairwise_surv_loglik(kernel(0.3, 0.2), current) ≈ expected(0.3, 0.2, t)
    end
    f(x) = pairwise_surv_loglik(kernel(x[1], x[2]), context_data(x[3]), layout)
    reference(x) = expected(x[1], x[2], x[3])
    x = [0.3, 0.2, 2.0]
    @test ForwardDiff.gradient(f, x) ≈ ForwardDiff.gradient(reference, x)
    @test DifferentiationInterface.gradient(f, AutoMooncake(), x) ≈
        ForwardDiff.gradient(reference, x)
end

struct CalendarInfections{T} <: InfectionLayer
    infection_time::Vector{T}
    infectious_time::Vector{T}
    removal_time::Vector{T}
    is_index::Vector{Bool}
    community_end::Float64
end
EpiBranch.contact_structure(::CalendarInfections) = [[2], [1]]
function calendar_data(t, opening)
    return CalendarInfections(
        [t, oftype(t, 4)],
        [opening, oftype(opening, 5)], [oftype(t, 6), oftype(t, 7)], [true, false], 0.0
    )
end

@testset "Calendar-time pair kernels" begin
    before, after, date = 0.4, 0.1, 3.0
    kernel = PairKernel(ctx -> Exponential(1.0); calendar = Steps([date], [before, after]))
    integrated(t) = before * min(t, date) + after * max(t - date, 0.0)
    for opening in (1.0, 3.5)
        interval = EpiBranch.pair_kernel(kernel, 1, 2, 0.0, opening)
        for d in (opening + 0.2, opening + 2.1)
            @test EpiBranch.cumhazard(interval, d - opening) ≈
                integrated(d) - integrated(opening)
            @test exp(EpiBranch.loghazard(interval, d - opening)) ≈
                (d < date ? before : after)
        end
    end
    interval = EpiBranch.pair_kernel(kernel, 1, 2, 0.0, 1.0)
    rng = StableRNG(233)
    draws = [rand(rng, interval) for _ in 1:10000]
    @test count(<=(4.0), draws) / length(draws) ≈
        1 - exp(-EpiBranch.cumhazard(interval, 4.0)) atol = 0.02
    @test_throws ArgumentError EpiBranch.pair_kernel(kernel, 1, 2, 0.0)
    @test_throws ArgumentError Steps([1.0, 0.5], [1.0, 1.0, 1.0])
    @test_throws ArgumentError Steps([1.0], [1.0, -0.5])
    @test_throws ArgumentError Steps([1.0], [1.0])
    rows = PairwiseSurvivalData([2], [0.0], [1.0], [true])
    @test_throws ArgumentError pairwise_surv_loglik(kernel, rows)

    data = calendar_data(1.0, 2.0)
    layout = compile_contact_pairs(data)
    @test pairwise_surv_loglik(kernel, data, layout) ≈ log(0.1) - 0.5
    @test pairwise_surv_loglik(kernel, calendar_data(1.0, 3.5), layout) ≈ log(0.1) - 0.05
    @test pairwise_surv_loglik(kernel, calendar_data(1.0, Inf), layout) == -Inf
    @test pairwise_surv_loglik(kernel, calendar_data(1.0, NaN), layout) == -Inf

    # A single step's rate and its breakpoint are both differentiable, since the
    # cumulative hazard splits into a scaled difference of the profile's own.
    f(x) = pairwise_surv_loglik(
        PairKernel(ctx -> Exponential(1.0); calendar = Steps([x[3]], [x[1], x[2]])),
        data, layout
    )
    reference(x) = begin
        integ(t) = x[1] * min(t, x[3]) + x[2] * max(t - x[3], 0.0)
        log(x[2]) - (integ(4.0) - integ(2.0))
    end
    x = [before, after, date]
    @test f(x) ≈ reference(x)
    @test ForwardDiff.gradient(f, x) ≈ ForwardDiff.gradient(reference, x)
    @test DifferentiationInterface.gradient(f, AutoMooncake(), x) ≈
        ForwardDiff.gradient(reference, x)

    # A pair's own calendar, returned from the callback, evaluates the same as the
    # kernel-level schedule.
    contextual = PairKernel(c -> (profile = Exponential(1.0), calendar = Steps([date], [before, after])))
    @test pairwise_surv_loglik(contextual, data, layout) ≈
        pairwise_surv_loglik(kernel, data, layout)
    # A named tuple without a calendar keeps the kernel's own schedule.
    profile_only = PairKernel(
        c -> (profile = Exponential(1.0),);
        calendar = Steps([date], [before, after])
    )
    @test pairwise_surv_loglik(profile_only, data, layout) ==
        pairwise_surv_loglik(kernel, data, layout)
    @test EpiBranch.pair_kernel(PairKernel(c -> (profile = Exponential(2.0),)), 1, 2, 0.0) ==
        Exponential(2.0)

    # An opening for which `opening + (break - opening) < break` must still
    # reach the break rather than repeating the same segment forever.
    b, o = 55.123, 21.26132005631202
    @test o + (b - o) < b
    loop_risk = EpiBranch.pair_kernel(
        PairKernel(ctx -> Exponential(100.0); calendar = Steps([b], [1.0, 0.5])),
        1, 2, 0.0, o
    )
    @test invlogccdf(loop_risk, -1.0) ≈ (b - o) + (100 - (b - o)) / 0.5

    # The kernel is a continuous univariate distribution, so the generic
    # distribution methods apply without kernel-specific ones.
    @test EpiBranch._CalendarScaledKernel <: ContinuousUnivariateDistribution
    @test EpiBranch.prepare_community_hazard(loop_risk) === loop_risk
    @test EpiBranch._ext_partype(loop_risk, 3) == Distributions.partype(loop_risk)

    # A later segment that starts beyond the support of a bounded profile must
    # not subtract one infinite cumulative hazard from another: the contact is
    # certain by then, whatever the calendar does after.
    past_support = EpiBranch._CalendarScaledKernel(
        Uniform(0.0, 5.0), Steps([30.0, 35.0], [1.0, 0.5, 0.25]), 20.0
    )
    @test EpiBranch.cumhazard(past_support, 12.0) == Inf
    @test EpiBranch.cumhazard(past_support, 20.0) == Inf
    @test logccdf(past_support, 12.0) == -Inf

    # Transmission stopped over the top of the support leaves survival mass.
    # The cumulative hazard stays finite and a large enough target gives
    # `Inf`. With transmission off throughout, every draw is `Inf`.
    halted = EpiBranch._CalendarScaledKernel(
        Uniform(0.0, 5.0), Steps([2.0], [1.0, 0.0]), 0.0
    )
    @test EpiBranch.cumhazard(halted, 5.0) ≈ -logccdf(Uniform(0.0, 5.0), 2.0)
    @test EpiBranch.cumhazard(halted, 8.0) ≈ -logccdf(Uniform(0.0, 5.0), 2.0)
    @test invlogccdf(halted, -100.0) == Inf
    @test invlogccdf(halted, -0.1) ≈ invlogccdf(Uniform(0.0, 5.0), -0.1)
    off = EpiBranch._CalendarScaledKernel(Uniform(0.0, 5.0), Steps(Float64[], [0.0]), 0.0)
    @test EpiBranch.cumhazard(off, 5.0) == 0.0
    @test invlogccdf(off, -0.5) == Inf

    # If transmission resumes beyond the support, the cumulative hazard jumps
    # immediately after the new segment starts. The inverse returns that boundary.
    resumed = EpiBranch._CalendarScaledKernel(
        Uniform(0.0, 5.0), Steps([7.0], [0.0, 1.0]), 0.0
    )
    @test EpiBranch.cumhazard(resumed, 5.0) == 0.0
    for target in (0.1, 1.0, 100.0)
        t = invlogccdf(resumed, -target)
        @test t == 7.0
        @test EpiBranch.cumhazard(resumed, t) <= target
        @test EpiBranch.cumhazard(resumed, nextfloat(t)) >= target
    end

    # A positive segment reaching the top of the support still settles there,
    # and a dual in the top is kept.
    settle_top(u, calendar) = invlogccdf(
        EpiBranch._CalendarScaledKernel(Uniform(0.0, u), calendar, 0.0), -100.0
    )
    @test ForwardDiff.derivative(u -> settle_top(u, Steps([2.0], [1.0, 1.0])), 5.0) == 1.0
    @test settle_top(5.0, Steps([7.0], [1.0, 0.0])) == 5.0
end

# A kernel written outside the package that inverts by itself and answers
# `Inf` once its total hazard of 1 is spent, while its `logccdf` at infinity
# reports no survival, declares the answer final through the public trait.
import Distributions
struct SpentKernel end
Distributions.logccdf(::SpentKernel, t::Real) = isfinite(t) ? -min(t, 1.0) : -Inf
Distributions.invlogccdf(::SpentKernel, lp::Real) = lp > -1.0 ? -lp : Inf
EpiBranch.infinite_draw_is_final(::SpentKernel) = true

@testset "infinite_draw_is_final is a kernel trait" begin
    @test !EpiBranch.infinite_draw_is_final(Exponential(1.0))
    @test EpiBranch._time_at_log_survival(SpentKernel(), -5.0) == Inf
    @test EpiBranch._time_at_log_survival(SpentKernel(), -0.5) ≈ 0.5
end

# A smooth seasonal calendar schedule, `rate * (1 + amplitude * sin(2πt / period))`,
# integrated by quadrature where `Steps` is integrated segment by segment.
struct SeasonalSchedule{T <: Real}
    rate::T
    amplitude::T
    period::Float64
end
function EpiBranch.calendar_multiplier(s::SeasonalSchedule, t)
    return s.rate * (1 + s.amplitude * sin(2π * t / s.period))
end
EpiBranch.calendar_shape(::SeasonalSchedule) = EpiBranch.SmoothCalendar()
EpiBranch.calendar_bound(s::SeasonalSchedule) = s.rate * (1 + abs(s.amplitude))
# The antiderivative of the multiplier, for analytical cumulative hazards.
function seasonal_integral(s::SeasonalSchedule, t)
    return s.rate * (t - s.amplitude * s.period / 2π * cos(2π * t / s.period))
end

# The second case records a future intervention on a different, pending host.
struct RecordKernelPolicy <: AbstractIntervention end
function EpiBranch.resolve_individual!(::RecordKernelPolicy, ind, state)
    ind.id == 2 || return nothing
    individuals(state)[3].state[:policy_time] = ind.infection_time + 0.5
    return nothing
end

# The same two-rate law used directly as a contact-interval profile, with no
# calendar interpretation: `date` is a threshold in elapsed time since the
# infector's own opening.
function state_policy_law(before, after, date)
    isfinite(date) || return Exponential(inv(before))
    survival = exp(-before * date)
    return MixtureModel(
        [
            truncated(Exponential(inv(before)); upper = date),
            date + Exponential(inv(after)),
        ],
        [1 - survival, survival]
    )
end

struct WaitForKernelDay <: AbstractIntervention end
function EpiBranch.competing_risk(::WaitForKernelDay, parent, contact, state)
    return Risk(block_probability = state.max_infection_time < 1.0 ? 1.0 : 0.0)
end

# Moves the record of every host on every case, which makes the race redraw
# pending contacts at each step. A kernel whose records never move takes the
# ordinary path, as the equivalence test below checks. A test of redrawing
# therefore has to make something move.
struct TickEveryCase <: AbstractIntervention end
function EpiBranch.resolve_individual!(::TickEveryCase, ind, state)
    for person in individuals(state)
        person.state[:tick] = state.cumulative_cases
    end
    return nothing
end
tick_state(ind) = (tick = get(ind.state, :tick, 0)::Int,)

# A multiplier that is zero until calendar day 3 and then rises linearly, so
# quadrature meets exact zeros and a kink.
struct RampSchedule end
EpiBranch.calendar_multiplier(::RampSchedule, t) = max(zero(t), t - 3)
EpiBranch.calendar_shape(::RampSchedule) = EpiBranch.SmoothCalendar()

# A multiplier whose integral over all time is finite.
struct DecayingSchedule end
EpiBranch.calendar_multiplier(::DecayingSchedule, t) = exp(-t)
EpiBranch.calendar_shape(::DecayingSchedule) = EpiBranch.SmoothCalendar()

struct BreaklessSchedule end
EpiBranch.calendar_multiplier(::BreaklessSchedule, t) = 1.0

@testset "Smooth calendar schedules" begin
    seasonal = SeasonalSchedule(0.5, 0.8, 10.0)
    @test EpiBranch.calendar_shape(seasonal) === EpiBranch.SmoothCalendar()
    @test Smooth(t -> 2t)(3.0) == 6.0
    @test EpiBranch.calendar_shape(Steps([1.0], [1.0, 2.0])) ===
        EpiBranch.PiecewiseConstantCalendar()
    @test EpiBranch.calendar_multiplier(Steps([1.0], [1.0, 2.0]), 1.0) == 2.0
    @test EpiBranch.next_calendar_break(Steps([1.0, 2.0], [1.0, 2.0, 3.0]), 1.0) == 2.0
    @test EpiBranch.next_calendar_break(Steps([1.0], [1.0, 2.0]), 1.0) == Inf
    # `Steps` and `Seasonal` both have a known largest multiplier; a plain
    # function, or a schedule that declares none, does not.
    @test EpiBranch.calendar_bound(Steps([1.0, 2.0], [0.4, 1.0, 0.2])) == 1.0
    @test EpiBranch.calendar_bound(Seasonal(; amplitude = 0.3, peak_day = 5.0)) == 1.3
    @test EpiBranch.calendar_bound(t -> 1 + t) === nothing
    @test EpiBranch.calendar_bound(RampSchedule()) === nothing
    # A piecewise-constant schedule must say where it breaks.
    breakless = PairKernel(ctx -> Exponential(1.0); calendar = BreaklessSchedule())
    @test_throws MethodError EpiBranch.cumhazard(
        EpiBranch.pair_kernel(breakless, 1, 2, 0.0, 1.0), 1.0
    )

    kernel = PairKernel(ctx -> Exponential(2.0); calendar = seasonal)
    profile_rate = 0.5
    integrated(o, τ) = profile_rate *
        (seasonal_integral(seasonal, o + τ) - seasonal_integral(seasonal, o))
    for opening in (0.0, 2.0, 7.5)
        interval = EpiBranch.pair_kernel(kernel, 1, 2, 0.0, opening)
        @test EpiBranch.cumhazard(interval, 0.0) == 0
        for τ in (0.3, 4.0, 17.0)
            @test EpiBranch.cumhazard(interval, τ) ≈ integrated(opening, τ)
            @test exp(EpiBranch.loghazard(interval, τ)) ≈
                profile_rate * EpiBranch.calendar_multiplier(seasonal, opening + τ)
        end
        # The same hazard is given an end, because an unending window cannot be
        # inverted under a function calendar.
        closed = EpiBranch.pair_kernel(
            PairKernel(ctx -> HazardKernel(t -> profile_rate; upper = 1000.0); calendar = seasonal),
            1, 2, 0.0, opening
        )
        for lp in (-0.01, -1.0, -4.0)
            @test logccdf(closed, invlogccdf(closed, lp)) ≈ lp
        end
    end
    interval = EpiBranch.pair_kernel(kernel, 1, 2, 0.0, 2.0)
    @test EpiBranch.cumhazard(interval, Inf) == Inf
    @test invlogccdf(interval, -Inf) == Inf
    @test invlogccdf(interval, 0.0) == 0
    @test_throws ArgumentError EpiBranch.cumhazard(interval, -1.0)
    @test_throws ArgumentError invlogccdf(interval, 0.5)
    @test minimum(interval) == 0
    @test Distributions.partype(interval) == Float64

    # Simulated contact intervals follow the integrated hazard: the largest gap
    # between their empirical and exact distribution functions is within a
    # Kolmogorov–Smirnov bound.
    rng = StableRNG(233)
    n = 4000
    drawn_from = EpiBranch.pair_kernel(
        PairKernel(ctx -> HazardKernel(t -> profile_rate; upper = 1000.0); calendar = seasonal),
        1, 2, 0.0, 2.0
    )
    draws = sort([rand(rng, drawn_from) for _ in 1:n])
    exact = [1 - exp(-integrated(2.0, t)) for t in draws]
    @test maximum(abs.(exact .- (1:n) ./ n)) < 1.63 / sqrt(n)

    # The ramp is zero before its kink, so nothing happens there.
    ramp = EpiBranch.pair_kernel(
        PairKernel(ctx -> Exponential(1.0); calendar = RampSchedule()), 1, 2, 0.0, 1.0
    )
    @test EpiBranch.cumhazard(ramp, 2.0) == 0
    @test EpiBranch.cumhazard(ramp, 4.0) ≈ 2.0
    @test_throws ArgumentError invlogccdf(ramp, -2.0)
    ramp_ended = EpiBranch.pair_kernel(
        PairKernel(ctx -> HazardKernel(t -> 1.0; upper = 100.0); calendar = RampSchedule()),
        1, 2, 0.0, 1.0
    )
    @test invlogccdf(ramp_ended, -2.0) ≈ 4.0
    @test exp(EpiBranch.loghazard(ramp, 1.0)) == 0

    # A survival that never falls below the target has no contact time.
    decaying = EpiBranch.pair_kernel(
        PairKernel(ctx -> Exponential(1.0); calendar = DecayingSchedule()), 1, 2, 0.0, 0.0
    )
    @test EpiBranch.cumhazard(decaying, 30.0) ≈ 1 - exp(-30.0)
    @test_throws ArgumentError invlogccdf(decaying, -2.0)
    ended = EpiBranch.pair_kernel(
        PairKernel(ctx -> HazardKernel(t -> 1.0; upper = 50.0); calendar = DecayingSchedule()),
        1, 2, 0.0, 0.0
    )
    @test invlogccdf(ended, -0.5) ≈ log(2)
    @test invlogccdf(ended, -2.0) == Inf

    # A bounded profile has no survival past its support, and every contact
    # falls inside it.
    bounded = EpiBranch.pair_kernel(
        PairKernel(ctx -> Uniform(0.0, 3.0); calendar = seasonal), 1, 2, 0.0, 2.0
    )
    @test EpiBranch.cumhazard(bounded, 3.0) == Inf
    flat = EpiBranch.pair_kernel(
        PairKernel(ctx -> Uniform(0.0, 3.0); calendar = SeasonalSchedule(1.0, 0.0, 10.0)),
        1, 2, 0.0, 2.0
    )
    @test EpiBranch.cumhazard(flat, 1.0) ≈ -logccdf(Uniform(0.0, 3.0), 1.0)
    @test 0 < invlogccdf(bounded, -50.0) <= 3.0
    @test 0 < invlogccdf(bounded, -0.5) < 3.0

    # The schedule's parameters are differentiable through the quadrature.
    data = calendar_data(1.0, 2.0)
    layout = compile_contact_pairs(data)
    f(x) = pairwise_surv_loglik(
        PairKernel(ctx -> Exponential(1.0); calendar = SeasonalSchedule(x[1], x[2], 10.0)),
        data, layout
    )
    reference(x) = begin
        s = SeasonalSchedule(x[1], x[2], 10.0)
        log(EpiBranch.calendar_multiplier(s, 4.0)) -
            (seasonal_integral(s, 4.0) - seasonal_integral(s, 2.0))
    end
    x = [0.5, 0.8]
    @test f(x) ≈ reference(x)
    @test ForwardDiff.gradient(f, x) ≈ ForwardDiff.gradient(reference, x)

    # A drawn interval is differentiable in the schedule's parameters too:
    # with Λ(t) = target, dt/dθ = -(∂Λ/∂θ) / λ(t).
    opening = 2.0
    target = 0.7
    draw(x) = invlogccdf(
        EpiBranch.pair_kernel(
            PairKernel(
                ctx -> HazardKernel(t -> 1.0; upper = 1000.0);
                calendar = SeasonalSchedule(x[1], x[2], 10.0)
            ),
            1, 2, 0.0, opening
        ),
        -target
    )
    t = draw(x)
    s = SeasonalSchedule(x[1], x[2], 10.0)
    @test seasonal_integral(s, opening + t) - seasonal_integral(s, opening) ≈ target
    implicit = -ForwardDiff.gradient(
        y -> begin
            sy = SeasonalSchedule(y[1], y[2], 10.0)
            seasonal_integral(sy, opening + t) - seasonal_integral(sy, opening)
        end, x
    ) ./ EpiBranch.calendar_multiplier(s, opening + t)
    @test ForwardDiff.gradient(draw, x) ≈ implicit rtol = 1.0e-6

    # Near a trough of the schedule the hazard is tiny. The draw must still
    # solve its own cumulative hazard, so the step cannot move it by more than
    # the bisection's last interval.
    deep(y) = PairKernel(
        ctx -> HazardKernel(t -> 1.0; upper = 1000.0);
        calendar = SeasonalSchedule(y[1], y[2], 10.0)
    )
    y = [1.0, 1.0 - 1.0e-9]
    trough = seasonal_integral(SeasonalSchedule(y[1], y[2], 10.0), 7.5) -
        seasonal_integral(SeasonalSchedule(y[1], y[2], 10.0), 0.0)
    near = EpiBranch.pair_kernel(deep(y), 1, 2, 0.0, 0.0)
    t_near = invlogccdf(near, -trough)
    @test EpiBranch.cumhazard(near, t_near) ≈ trough rtol = 1.0e-8
    drawn(y) = invlogccdf(EpiBranch.pair_kernel(deep(y), 1, 2, 0.0, 0.0), -trough)
    @test drawn(y) == t_near
    @test all(isfinite, ForwardDiff.gradient(drawn, y))
end

# The antiderivative of `Seasonal`'s multiplier, for analytical cumulative
# hazards.
seasonal_integral(s::Seasonal, t) =
    t + s.amplitude * s.period / 2π * sin(2π * (t - s.peak_day) / s.period)

@testset "Seasonal calendar" begin
    @test_throws ArgumentError Seasonal(amplitude = 1.5, peak_day = 30.0)
    @test_throws ArgumentError Seasonal(amplitude = -0.1, peak_day = 30.0)
    s = Seasonal(amplitude = 0.6, peak_day = 30.0)
    @test s.period == 365.2425
    @test EpiBranch.calendar_shape(s) === EpiBranch.SmoothCalendar()
    @test EpiBranch.calendar_multiplier(s, 30.0) ≈ 1.6
    @test EpiBranch.calendar_multiplier(s, 30.0 + 365.2425 / 2) ≈ 0.4

    kernel = PairKernel(context -> Exponential(4.0); calendar = s)
    interval = EpiBranch.pair_kernel(kernel, 1, 2, 0.0, 100.0)
    @test EpiBranch.cumhazard(interval, 2.0) ≈
        0.25 * (seasonal_integral(s, 102.0) - seasonal_integral(s, 100.0))
    @test EpiBranch.cumhazard(interval, 2.0) ≈ 0.6026949328797594

    # A kernel whose integration stops at `upper` keeps a finite total under
    # the calendar too, so the race can still tell it from a window that
    # never closes.
    bounded = PairKernel(context -> HazardKernel(t -> 2.0; upper = 1.0); calendar = s)
    bounded_interval = EpiBranch.pair_kernel(bounded, 1, 2, 0.0, 100.0)
    @test isfinite(logccdf(bounded_interval, Inf))
    @test EpiBranch.cumhazard(bounded_interval, Inf) ≈
        EpiBranch.cumhazard(bounded_interval, 1.0)
    @test EpiBranch.cumhazard(bounded_interval, 50.0) ≈
        EpiBranch.cumhazard(bounded_interval, 1.0)

    # Just past a late onset the integral must start where the hazard does,
    # or quadrature's first pass over the whole range sees only zeros.
    late = PairKernel(
        context -> HazardKernel(t -> 2.0; onset = 15.0, upper = 20.0); calendar = t -> 1.0
    )
    late_interval = EpiBranch.pair_kernel(late, 1, 2, 0.0, 100.0)
    bare = HazardKernel(t -> 2.0; onset = 15.0, upper = 20.0)
    for tau in (15.01, 15.05, 17.0)
        @test EpiBranch.cumhazard(late_interval, tau) ≈ EpiBranch.cumhazard(bare, tau)
    end

    # A support's bottom that holds the parameter keeps its own boundary
    # term in the derivative.
    for (shift_of, tau) in ((θ -> Exponential(5.0) + θ, 8.0), (θ -> Uniform(θ, θ + 5.0), 5.0))
        d_shift = ForwardDiff.derivative(3.0) do θ
            shifted = PairKernel(context -> shift_of(θ); calendar = t -> 1.0)
            EpiBranch.cumhazard(EpiBranch.pair_kernel(shifted, 1, 2, 0.0, 100.0), tau)
        end
        @test d_shift ≈ ForwardDiff.derivative(θ -> EpiBranch.cumhazard(shift_of(θ), tau), 3.0)
    end

    # Drawing through the calendar differentiates in a support end as the
    # bare profile does, and runs for a shifted profile.
    d_draw = ForwardDiff.derivative(3.0) do θ
        top = PairKernel(context -> Uniform(0.0, θ); calendar = t -> 1.0)
        invlogccdf(EpiBranch.pair_kernel(top, 1, 2, 0.0, 100.0), -0.5)
    end
    @test d_draw ≈ ForwardDiff.derivative(θ -> invlogccdf(Uniform(0.0, θ), -0.5), 3.0)
    d_run = ForwardDiff.derivative(3.0) do θ
        moved = PairKernel(
            context -> truncated(Exponential(5.0), 0.0, 50.0) + θ;
            calendar = Seasonal(amplitude = 0.0, peak_day = 0.0)
        )
        invlogccdf(EpiBranch.pair_kernel(moved, 1, 2, 0.0, 100.0), -0.5)
    end
    @test isfinite(d_run)

    # The same holds for a named profile whose support starts above zero.
    for profile in (Uniform(15.0, 20.0), truncated(Exponential(5.0), 10.0, Inf))
        shifted = PairKernel(context -> profile; calendar = t -> 1.0)
        shifted_interval = EpiBranch.pair_kernel(shifted, 1, 2, 0.0, 100.0)
        for tau in (minimum(profile) + 0.01, minimum(profile) + 0.05)
            @test EpiBranch.cumhazard(shifted_interval, tau) ≈
                EpiBranch.cumhazard(profile, tau)
        end
    end

    # A bounded named support whose top holds the parameter still
    # differentiates through the calendar.
    d_top = ForwardDiff.derivative(3.0) do θ
        ck = EpiBranch._CalendarScaledKernel(Uniform(0.0, θ), s, 100.0)
        EpiBranch.cumhazard(ck, 1.0)
    end
    @test isfinite(d_top) && d_top < 0

    # A plain callable reproduces the same hazard, read as a smooth schedule.
    seasonal(t) = 1 + 0.6 * cos(2π * (t - 30.0) / 365.2425)
    @test EpiBranch.calendar_shape(seasonal) === EpiBranch.SmoothCalendar()
    plain_kernel = PairKernel(context -> Exponential(4.0); calendar = seasonal)
    plain_interval = EpiBranch.pair_kernel(plain_kernel, 1, 2, 0.0, 100.0)
    @test EpiBranch.cumhazard(plain_interval, 2.0) ≈ EpiBranch.cumhazard(interval, 2.0)

    # `amplitude` and `peak_day` are both differentiable.
    data = calendar_data(1.0, 2.0)
    layout = compile_contact_pairs(data)
    f(x) = pairwise_surv_loglik(
        PairKernel(ctx -> Exponential(1.0); calendar = Seasonal(amplitude = x[1], peak_day = x[2])),
        data, layout
    )
    reference(x) = begin
        sched = Seasonal(amplitude = x[1], peak_day = x[2])
        log(EpiBranch.calendar_multiplier(sched, 4.0)) -
            (seasonal_integral(sched, 4.0) - seasonal_integral(sched, 2.0))
    end
    x = [0.5, 80.0]
    @test f(x) ≈ reference(x)
    @test ForwardDiff.gradient(f, x) ≈ ForwardDiff.gradient(reference, x)
end

struct StateKernelInfections{T} <: InfectionLayer
    infection_time::Vector{T}
    infectious_time::Vector{T}
    removal_time::Vector{T}
    is_index::Vector{Bool}
    community_end::Float64
end
EpiBranch.contact_structure(::StateKernelInfections) = [[2], [1]]

@testset "Recorded pair state" begin
    data = StateKernelInfections([0.0, 3.0], [1.0, 4.0], [5.0, 6.0], [true, false], 0.0)
    layout = compile_contact_pairs(data)
    callback(c, a, b) = Exponential(
        exp(a.log_scale + b.log_scale + c.infector_infection_time)
    )
    records = [(log_scale = 0.1,), (log_scale = 0.3,)]
    kernel = PairKernel(callback; state = records)
    @test mean(EpiBranch.pair_kernel(kernel, 1, 2, 0.0)) ≈ exp(0.4)
    @test pairwise_surv_loglik(kernel, data, layout) ≈ -0.4 - 2exp(-0.4)
    live = PairKernel(callback; state = ind -> (log_scale = ind.state[:log_scale]::Float64,), watches = (:log_scale,))
    @test_throws ArgumentError pairwise_surv_loglik(live, data, layout)
    @test_throws ArgumentError pairwise_surv_loglik(
        kernel,
        PairwiseSurvivalData([2], [0.0], [1.0], [true])
    )
    f(x) = pairwise_surv_loglik(
        PairKernel(
            callback; state = [
                (log_scale = x[1],),
                (log_scale = x[2],),
            ]
        ), data, layout
    )
    reference(x) = -sum(x) - 2exp(-sum(x))
    x = [0.1, 0.3]
    @test ForwardDiff.gradient(f, x) ≈ ForwardDiff.gradient(reference, x)
    @test DifferentiationInterface.gradient(f, AutoMooncake(), x) ≈
        ForwardDiff.gradient(reference, x)

    state = EpiBranch.new_state(BranchingProcess(Poisson(0.0)), [], NoAttributes(), StableRNG(233))
    EpiBranch.add_individuals!(state, 2, [])
    for (ind, record) in zip(individuals(state), records)
        ind.state[:log_scale] = record.log_scale
        ind.state[:history] = [1.0]
    end
    saved = record_kernel(live, state)
    @test saved.state == records
    @test pairwise_surv_loglik(saved, data, layout) ≈ reference(x)
    @test record_kernel(Exponential(), state) == Exponential()
    history = record_kernel(PairKernel(callback; state = ind -> ind.state[:history], watches = (:history,)), state)
    push!(individuals(state)[1].state[:history], 2.0)
    @test history.state[1] == [1.0]
    @test !(saved.state isa Function)
    # Extracted records cannot move, so the recorded kernel watches nothing and
    # a race given it keeps the ordinary path.
    @test EpiBranch.watched_records(saved) == ()
    @test EpiBranch.watched_records(history) == ()

    # A calendar schedule is carried through recording unchanged, and a kernel
    # with one is live exactly when its host state is.
    calendar_live = PairKernel(
        (c, a, b) -> Exponential(2.0);
        state = ind -> (tag = 0.0,), calendar = Steps([5.0], [1.0, 0.5]), watches = ()
    )
    @test calendar_live.state isa Function
    recorded_calendar = record_kernel(calendar_live, state)
    @test recorded_calendar.calendar === calendar_live.calendar
    @test !(recorded_calendar.state isa Function)
end

@testset "Differentiable recorded event dates" begin
    data = StateKernelInfections([0.0, 3.0], [1.0, 4.0], [5.0, 6.0], [true, false], 0.0)
    layout = compile_contact_pairs(data)
    f = function (x)
        records = [(date = x[3],), (date = x[3],)]
        callback = function (c, a, b)
            (profile = Exponential(1.0), calendar = Steps([b.date], [x[1], x[2]]))
        end
        pairwise_surv_loglik(PairKernel(callback; state = records), data, layout)
    end
    reference(x) = log(x[2]) - x[1] * (x[3] - 1) - x[2] * (3 - x[3])
    x = [0.4, 0.1, 2.0]
    @test f(x) ≈ reference(x)
    @test ForwardDiff.gradient(f, x) ≈ ForwardDiff.gradient(reference, x)
    @test DifferentiationInterface.gradient(f, AutoMooncake(), x) ≈
        ForwardDiff.gradient(reference, x)
end

# Exercise the shared primitive without depending on a companion package.
function stateful_test_race(
        kernel, initial_times; interventions = (), introduction = nothing,
        seed = 233
    )
    rng = StableRNG(seed)
    progression = [Transition(:recovered; delay = 5.0, terminal = true)]
    state = EpiBranch.new_state(
        BranchingProcess(Poisson(0.0)), progression,
        NoAttributes(), rng
    )
    n = length(initial_times)
    EpiBranch.add_individuals!(state, n, interventions)
    targets = (i, st) -> (
        (
            j,
            EpiBranch.pair_kernel(
                kernel, i, j,
                individuals(st)[i].infection_time, individuals(st)[i].infection_time, st
            ),
        )
            for j in 1:n if j != i && !is_infected(individuals(st)[j])
    )
    EpiBranch._sellke_race!(
        state, collect(1:n), rng;
        seed! = (best, members, r) -> copyto!(best, initial_times),
        targets, from = :infection, until = (:recovered,), interventions,
        introduction, watches = (EpiBranch.watched_records(kernel),),
        projections = (EpiBranch.kernel_projection(kernel),)
    )
    return state
end

@testset "An unchanging live kernel leaves the race stream alone" begin
    seeds = [0.0; fill(Inf, 11)]
    for d in (Exponential(1.5), Weibull(2.0, 2.0), Gamma(3.0, 0.7))
        live = PairKernel((c, a, b) -> d; state = ind -> (tag = get(ind.state, :tag, 0.0)::Float64,), watches = (:tag,))
        @test isequal(
            [i.infection_time for i in stateful_test_race(d, seeds).individuals],
            [i.infection_time for i in stateful_test_race(live, seeds).individuals]
        )
    end
end

@testset "A mutable history is seen to change" begin
    state = EpiBranch.new_state(
        BranchingProcess(Poisson(0.0)), [], NoAttributes(),
        StableRNG(233)
    )
    EpiBranch.add_individuals!(state, 3, [])
    for ind in individuals(state)
        ind.state[:history] = Float64[]
    end
    members = [1, 2, 3]
    watched_keys = [:history]
    key_routes = [[1]]            # the one route reads `:history`
    snapshot = Any[
        EpiBranch._remember(EpiBranch._watched_value(individuals(state)[i], key))
            for key in watched_keys, i in members
    ]
    # Case 1 has an open opening that reaches member 2; member 3 is out of reach.
    openings = [
        EpiBranch._RouteOpening(0, 0, 0.0, Inf),
        EpiBranch._RouteOpening(1, 1, 0.0, 5.0),
    ]
    watch = EpiBranch._LiveWatch(3, 1)
    EpiBranch._watch_opening!(watch, 1, true)
    EpiBranch._watch_target!(watch, 2, 2)
    processed = [true, false, false]
    changed!(case, now = 1.0) = EpiBranch._records_changed!(
        snapshot, watched_keys, key_routes, state,
        members, case, now, watch, openings, processed
    )
    @test !changed!(1)
    # An intervention appending in place must not compare equal to its own
    # remembered record, which is why the race keeps a copy rather than an alias.
    push!(individuals(state)[2].state[:history], 1.0)
    @test changed!(1)
    @test !changed!(1)
    # No pending or future draw reads a member out of reach, and the settled
    # case's own record is only brought up to date.
    push!(individuals(state)[3].state[:history], 1.0)
    @test !changed!(1)
    push!(individuals(state)[1].state[:history], 1.0)
    @test !changed!(1)
    @test snapshot[1, 1] == [1.0]
    # Member 2 is compared once however many open openings reach it, and leaves
    # the watch once they have all closed.
    push!(openings, EpiBranch._RouteOpening(1, 1, 0.0, 8.0))
    EpiBranch._watch_opening!(watch, 1, true)
    EpiBranch._watch_target!(watch, 3, 2)
    @test sort(watch.tracked) == [1, 2]
    @test !changed!(1, 6.0)
    @test watch.open == [3]
    @test !changed!(1, 9.0)
    @test isempty(watch.tracked)
    push!(individuals(state)[2].state[:history], 2.0)
    @test !changed!(1, 9.0)
end

@testset "A layer host reads recorded times like an individual" begin
    columns = (
        onset_time = [2.0], trace_time = Union{Missing, Float64}[missing],
        isolation_time = [NaN],
    )
    host = EpiBranch._LayerHostState(columns, 1)
    @test host[:onset_time] == 2.0
    @test get(host, :onset_time, Inf) == 2.0
    # A missing entry is a time this host does not have.
    @test get(host, :trace_time, Inf) == Inf
    @test_throws KeyError host[:trace_time]
    @test haskey(host, :onset_time) && !haskey(host, :trace_time)
    # A NaN entry is a recorded value, as for an individual.
    @test isnan(host[:isolation_time]) && isnan(get(host, :isolation_time, Inf))
    @test haskey(host, :isolation_time)
    # A key the layer never recorded is an error, whatever the default.
    @test_throws ArgumentError get(host, :vaccination_time, Inf)
    # A column holding `missing` reads with a concrete type.
    read_trace(h) = get(h, :trace_time, Inf)
    @test @inferred(read_trace(host)) == Inf
end

@testset "Compaction keeps each member's live proposals" begin
    P = EpiBranch._Pending{Float64}
    # Member 1 has settled; member 2 lists proposals 3 then 1, with 2 unlinked by
    # a redraw; member 3 lists proposal 4.
    proposals = [
        P(2, 0, 1.5, true), P(3, 0, 0.5, true), P(4, 1, 2.5, false),
        P(5, 0, 3.0, true), P(6, 0, 0.7, true),
    ]
    head = [5, 3, 4]
    best = [0.7, 1.5, 3.0]
    represents = [5, 1, 4]
    queue = EpiBranch._EventQueue{Float64}()
    for (t, k, p) in [(0.5, 2, 2), (1.5, 2, 1), (3.0, 3, 4), (0.7, 1, 5)]
        EpiBranch._enqueue!(queue, EpiBranch._Event(t, k, p))
    end
    EpiBranch._compact_proposals!(
        queue, proposals, head, best, represents,
        [true, false, false]
    )
    @test length(proposals) == 3
    @test head[1] == 0 && represents[1] == 0
    chain = Float64[]
    q = head[2]
    while q != 0
        push!(chain, proposals[q].time)
        q = proposals[q].chain
    end
    @test chain == [2.5, 1.5]
    @test proposals[represents[2]].time == 1.5 && proposals[represents[2]].queued
    @test proposals[represents[3]].time == 3.0
    @test count(p -> p.queued, proposals) == 2
    @test sort(queue.heap) == [
        EpiBranch._Event(1.5, 2, represents[2]), EpiBranch._Event(3.0, 3, represents[3]),
    ]
end

@testset "Compaction keeps a deferred action's own event" begin
    # `member == 0` marks the event of a deferred action; `action_sink` on
    # the race queues it directly instead of building it from `proposals`.
    # Compaction must restore it, since the rebuild below would otherwise
    # drop it silently.
    P = EpiBranch._Pending{Float64}
    proposals = [P(1, 0, 1.0, true)]
    head = [1]
    best = [1.0]
    represents = [1]
    queue = EpiBranch._EventQueue{Float64}()
    EpiBranch._enqueue!(queue, EpiBranch._Event(1.0, 1, 1))
    EpiBranch._enqueue!(queue, EpiBranch._Event(0.5, 0, 3))
    EpiBranch._compact_proposals!(queue, proposals, head, best, represents, [false])
    @test EpiBranch._Event(0.5, 0, 3) in queue.heap
    @test EpiBranch._Event(1.0, 1, represents[1]) in queue.heap
end

@testset "Shared race refreshes live pair kernels" begin
    ties = PairKernel((c, a, b) -> Dirac(1.0); state = tick_state, watches = (:tick,))
    state = stateful_test_race(ties, [0.0, Inf, Inf]; interventions = [TickEveryCase()])
    @test [i.infection_time for i in individuals(state)] == [0.0, 1.0, 1.0]

    project(ind) = (date = get(ind.state, :policy_time, Inf)::Float64,)
    callback = function (c, a, b)
        (c.infector, c.susceptible) == (1, 2) && return Dirac(1.0)
        (c.infector, c.susceptible) == (1, 3) &&
            return state_policy_law(0.1, 1.0, b.date)
        return Dirac(20.0)
    end
    kernel = PairKernel(callback; state = project, watches = (:policy_time,))
    changed = stateful_test_race(
        kernel, [0.0, Inf, Inf];
        interventions = [RecordKernelPolicy()]
    )
    @test individuals(changed)[2].infection_time == 1.0
    @test individuals(changed)[3].state[:policy_time] == 1.5
    recorded = record_kernel(kernel, changed)
    @test logccdf(EpiBranch.pair_kernel(kernel, 1, 3, 0.0, 0.0, changed), 2.0) ≈
        logccdf(EpiBranch.pair_kernel(recorded, 1, 3, 0.0), 2.0)
    @test mean(EpiBranch.pair_kernel(Exponential(2.0), 1, 3, 0.0, 0.5, changed)) == 2.0
    @test logccdf(EpiBranch.pair_kernel(recorded, 1, 3, 0.0, 0.0, changed), 2.0) ≈
        logccdf(EpiBranch.pair_kernel(recorded, 1, 3, 0.0), 2.0)
    fixed = PairKernel((c, a, b) -> Exponential(1.0); state = [nothing, nothing])
    replay = stateful_test_race(fixed, [0.0, Inf])
    ordinary = stateful_test_race(Exponential(1.0), [0.0, Inf])
    @test isequal(
        [i.infection_time for i in individuals(replay)],
        [i.infection_time for i in individuals(ordinary)]
    )

    # Retried introductions must remain later than the admission boundary even
    # when another introduction settles and refreshes the remaining queue.
    inactive = PairKernel((c, a, b) -> Dirac(20.0); state = tick_state, watches = (:tick,))
    introduced = stateful_test_race(
        inactive, [0.1, 0.2, 0.3];
        interventions = [WaitForKernelDay(), TickEveryCase()],
        introduction = (Exponential(0.2), 3.0)
    )
    cases = filter(is_infected, individuals(introduced))
    @test length(cases) == 3
    @test all(i -> 1.0 <= i.infection_time <= 3.0, cases)
end

@testset "An undeclared read is caught rather than drawn from stale" begin
    # Same projection and the same policy-writing intervention as the
    # properly-declared kernel above, but `watches = ()` claims the
    # projection reads nothing: the race catches the broken claim as soon as
    # `:policy_time` is written, rather than keeping host 3's pending
    # contact at the rate it was drawn at.
    project(ind) = (date = get(ind.state, :policy_time, Inf)::Float64,)
    callback = function (c, a, b)
        (c.infector, c.susceptible) == (1, 2) && return Dirac(1.0)
        (c.infector, c.susceptible) == (1, 3) &&
            return state_policy_law(0.1, 1.0, b.date)
        return Dirac(20.0)
    end
    undeclared = PairKernel(callback; state = project, watches = ())
    @test_throws "watches" stateful_test_race(
        undeclared, [0.0, Inf, Inf]; interventions = [RecordKernelPolicy()]
    )
end

@testset "Moved records redraw pending contacts in a shared race" begin
    # Host 2 comes before host 3, so when host 3 settles at t = 1 every contact
    # to host 2 at t = 1 has been resolved; the redraw must not offer it again.
    two_atoms = DiscreteNonParametric([1.0, 2.0], [0.5, 0.5])
    atoms = PairKernel(
        (c, a, b) -> c.susceptible == 2 ? two_atoms : Dirac(1.0);
        state = tick_state, watches = (:tick,)
    )
    at_one = count(1:2000) do seed
        state = stateful_test_race(
            atoms, [0.0, Inf, Inf];
            interventions = [TickEveryCase()], seed
        )
        individuals(state)[2].infection_time == 1.0
    end / 2000
    @test isapprox(at_one, 0.5; atol = 0.04)

    # Every case moves every record, so a large race redraws, and compacts its
    # proposals, many times over; the hazards never change, so it spreads as an
    # ordinary kernel does.
    seeds = [0.0; fill(Inf, 29)]
    law = Exponential(4.0)
    live = PairKernel((c, a, b) -> law; state = tick_state, watches = (:tick,))
    early(state) = count(ind -> ind.infection_time < 1.0, individuals(state))
    redrawn = mean(
        early(
            stateful_test_race(live, seeds; interventions = [TickEveryCase()], seed)
        ) for seed in 1:1000
    )
    ordinary = mean(early(stateful_test_race(law, seeds; seed)) for seed in 1:1000)
    @test isapprox(redrawn, ordinary; atol = 0.6)
end

# Like `stateful_test_race`, but targets every household-mate regardless of
# whether they have already settled, and never closes a window on `:recovered`,
# so a progression with `:susceptible_again` can hold a losing proposal open
# until its target wanes.
function reinfecting_test_race(kernel, initial_times; interventions = (), seed = 1)
    rng = StableRNG(seed)
    progression = [
        Transition(:recovered; from = :infection, delay = 0.5),
        Transition(:susceptible_again; from = :recovered, delay = 1.0),
    ]
    state = EpiBranch.new_state(
        BranchingProcess(Poisson(0.0)), progression,
        NoAttributes(), rng
    )
    n = length(initial_times)
    EpiBranch.add_individuals!(state, n, interventions)
    targets = (i, st) -> (
        (
            j,
            EpiBranch.pair_kernel(
                kernel, i, j,
                individuals(st)[i].infection_time, individuals(st)[i].infection_time, st
            ),
        )
            for j in 1:n if j != i
    )
    EpiBranch._sellke_race!(
        state, collect(1:n), rng;
        seed! = (best, members, r) -> copyto!(best, initial_times),
        targets, from = :infection, until = (), interventions, max_time = 20.0,
        watches = (EpiBranch.watched_records(kernel),),
        projections = (EpiBranch.kernel_projection(kernel),)
    )
    return state
end

# Sets host 2's `:tick` the moment host 4 is infected, rather than host 2's
# own: a settled host's own record change is folded into its fresh opening
# without counting as a move (see `_records_changed!`), so only a change made
# by someone else's settling can exercise a held proposal's redraw.
struct _MarkSecondOnFourth <: EpiBranch.AbstractIntervention end
function EpiBranch.resolve_individual!(::_MarkSecondOnFourth, ind, state)
    ind.id == 4 && (individuals(state)[2].state[:tick] = 1)
    return nothing
end

@testset "A moved record redraws a held reinfection proposal" begin
    # Host 1 wins host 2 at t = 1; host 3's own proposal to host 2 loses and is
    # held, under `:tick == 0`, for t = 3. Host 4's infection at t = 2 flips
    # host 2's `:tick`, which host 3's held proposal reads; redrawn under
    # `:tick == 1` it falls at t = 8 instead, well past host 2's immunity
    # waning at t = 2.5, so the surviving time is when host 2 is actually
    # reinfected.
    function kernel_cb(c, a, b)
        c.susceptible == 2 && c.infector == 1 && return Dirac(1.0)
        c.susceptible == 2 && c.infector == 3 &&
            return b.tick == 0 ? Dirac(3.0) : Dirac(8.0)
        c.susceptible == 4 && c.infector == 1 && return Dirac(2.0)
        return Dirac(1.0e6)
    end
    kernel = PairKernel(kernel_cb; state = tick_state, watches = (:tick,))
    state = reinfecting_test_race(
        kernel, [0.0, Inf, 0.0, Inf]; interventions = [_MarkSecondOnFourth()]
    )
    @test individuals(state)[2].episodes[1].infection_time == 1.0
    @test individuals(state)[2].infection_time == 8.0
end

@testset "Live kernels outside a race" begin
    live = PairKernel((c, a, b) -> Exponential(1.0); state = tick_state, watches = (:tick,))
    @test EpiBranch.watched_records(live) == (:tick,)
    @test EpiBranch.watched_records(Exponential(1.0)) == ()
    @test EpiBranch.watched_records([Exponential(1.0), live]) == (:tick,)
    @test_throws ArgumentError EpiBranch.pair_kernel(live, 1, 2, 0.0)

    # A per-edge vector of identical kernels shares the projection behind them;
    # one with no projection to share at all gives nothing to check.
    @test EpiBranch.kernel_projection(live) === tick_state
    @test EpiBranch.kernel_projection([live, live]) === tick_state
    other_tick = ind -> (tick = get(ind.state, :tick, 0)::Int,)
    mismatched = PairKernel(
        (c, a, b) -> Exponential(1.0); state = other_tick, watches = (:tick,)
    )
    @test EpiBranch.kernel_projection([live, mismatched]) === nothing
    @test EpiBranch.kernel_projection([Exponential(1.0), live]) === nothing

    # A projection has to declare what it reads, and a kernel with nothing to
    # read has nothing to declare.
    @test_throws "must declare every" PairKernel((c, a, b) -> Exponential(1.0); state = tick_state)
    @test_throws "no records to watch" PairKernel(c -> Exponential(1.0); watches = (:tick,))
    @test_throws "no records to watch" PairKernel(
        (c, a, b) -> Exponential(1.0); state = [nothing, nothing], watches = (:tick,)
    )
    # A bare `Symbol` is a declaration too, wherever it is passed.
    @test_throws "no records to watch" PairKernel(c -> Exponential(1.0); watches = :tick)
    @test_throws "`Symbol`s" PairKernel(
        (c, a, b) -> Exponential(1.0); state = tick_state, watches = ("tick",)
    )
    # A race needs one declaration per route, in route order.
    @test_throws ArgumentError EpiBranch._route_watch_keys(((:tick,),), 2)

    # Every opening takes a slot whether or not its route is watched, so an
    # opening's position in `openings` is its position in the watch.
    watch = EpiBranch._LiveWatch(3, 2)
    EpiBranch._watch_opening!(watch, 1, false)
    EpiBranch._watch_opening!(watch, 1, true)
    @test length(watch.reach) == 3            # the seeds' slot and these two
    @test watch.source == [0, 1, 1]
    @test watch.opened_by[1] == [3]

    state = EpiBranch.new_state(
        BranchingProcess(Poisson(0.0)), [], NoAttributes(),
        StableRNG(1)
    )
    EpiBranch.add_individuals!(state, 3, [])
    individuals(state)[1].state[:onset_time] = 2.0
    individuals(state)[2].state[:onset_time] = NaN
    columns = EpiBranch._host_time_columns(state, (:onset_time, :policy_time))
    @test isequal(columns.onset_time, [2.0, NaN, missing])
    @test all(ismissing, columns.policy_time)
end

struct _UndeclaredKernel end
struct _DeclaredKernel end
EpiBranch.watched_records(::_DeclaredKernel) = ()

@testset "A kernel type that declares nothing is refused" begin
    @test_throws ArgumentError EpiBranch.watched_records(_UndeclaredKernel())
    @test EpiBranch.watched_records(_DeclaredKernel()) == ()
    @test EpiBranch.watched_records(Exponential(1.0)) == ()
    @test EpiBranch.watched_records((i, j) -> Exponential(1.0)) == ()
    @test EpiBranch.watched_records(nothing) == ()
    @test_throws ArgumentError EpiBranch.watched_records([_UndeclaredKernel()])
end

@testset "A draw with no contact stops on remaining_hazard" begin
    profile = Gamma(2.0, 3.0)
    hazard = t -> 0.5 * pdf(profile, t)
    remaining = t -> 0.5 * ccdf(profile, t)
    cal = Seasonal(; amplitude = 0.3, peak_day = 10.0)
    plain = HazardKernel(hazard; remaining)
    scaled = EpiBranch._CalendarScaledKernel(plain, cal, 3.0)
    @test EpiBranch.remaining_hazard(plain, 4.0) == remaining(4.0)
    @test EpiBranch.remaining_hazard(HazardKernel(hazard), 4.0) === nothing
    @test EpiBranch.remaining_hazard(
        ProfileKernel(0.5, profile), 4.0
    ) ≈ 0.5 * ccdf(profile, 4.0)
    # The issue's slow case: a heavy-tailed hazard whose search took minutes
    # before. Count hazard evaluations rather than time them.
    evals = Ref(0)
    slow = HazardKernel(
        t -> (evals[] += 1; 0.5 / (1 + t)^2); remaining = t -> 0.5 / (1 + t)
    )
    for k in (plain, scaled, slow, EpiBranch._CalendarScaledKernel(slow, cal, 3.0))
        evals[] = 0
        # Beyond the total hazard, 0.5 (1.3 under the calendar's bound).
        @test invlogccdf(k, -2.0) == Inf
        @test evals[] < 2000
    end
    # The target is below the calendar bound times the remaining hazard
    # (1.3 * 0.5 = 0.65) but past the total the calendar leaves from day 100
    # (about 0.5). The bounded search itself must end it.
    for k in (
            EpiBranch._CalendarScaledKernel(slow, cal, 100.0),
            # Without a calendar bound, the search ends only when the remaining hazard runs out.
            EpiBranch._CalendarScaledKernel(
                HazardKernel(
                    t -> (evals[] += 1; 0.5 * pdf(profile, t));
                    remaining
                ), t -> 1.0 + 0.3 * cos(t), 100.0
            ),
        )
        evals[] = 0
        @test invlogccdf(k, -0.6) == Inf
        # Every day is walked, about fifteen evaluations each, until the
        # remaining hazard runs out.
        @test evals[] < 50_000
    end
    # A target the kernel does reach is unchanged by the bound.
    for target in (0.05, 0.2, 0.4)
        @test invlogccdf(plain, -target) ≈ invlogccdf(HazardKernel(hazard; upper = 200.0), -target)
        @test invlogccdf(scaled, -target) ≈
            invlogccdf(
            EpiBranch._CalendarScaledKernel(HazardKernel(hazard; upper = 200.0), cal, 3.0), -target
        )
    end
end

@testset "A Steps calendar ending above zero draws in closed form" begin
    cal = Steps(collect(1.0:250.0), fill(1.0e-6, 251))
    k = EpiBranch._CalendarScaledKernel(Exponential(1.0), cal, 0.0)
    @test logccdf(k, 1.0e6) ≈ -1.0
    @test invlogccdf(k, -1.0) ≈ 1.0e6
    rng = StableRNG(1)
    rand(rng, k)
    @test @elapsed(
        for _ in 1:2000
            rand(rng, k)
        end
    ) < 1.0
    late = EpiBranch._CalendarScaledKernel(Exponential(1.0), Steps([1000.0], [1.0e-6, 1.0e-6]), 0.0)
    @test invlogccdf(late, -1.0) ≈ 1.0e6
end

@testset "A function calendar keeps a short peak inside a long window" begin
    calendar(t) = 20 <= t < 20.5 ? 10.0 : 0.5
    k = EpiBranch._CalendarScaledKernel(Exponential(1.0), calendar, 0.0)
    @test -logccdf(k, 30.0) ≈ 19.75 rtol = 1.0e-3
    @test -logccdf(k, 20.6) ≈ 15.05 rtol = 1.0e-3
    # The inverse needs the window to end.
    @test_throws ArgumentError invlogccdf(k, -19.75)
    closed = EpiBranch._CalendarScaledKernel(HazardKernel(t -> 1.0; upper = 40.0), calendar, 0.0)
    @test invlogccdf(closed, -19.75) ≈ 30.0 rtol = 1.0e-3
    @test invlogccdf(closed, -15.05) ≈ 20.6 rtol = 1.0e-3
end

@testset "A function calendar keeps a short peak after day 1000" begin
    # A rate of 1/4000 with a half-day peak at ten times that.
    calendar(t) = 4000 <= t < 4000.5 ? 10.0 : 1.0
    exact(τ) = (τ + 9 * clamp(τ - 4000.0, 0.0, 0.5)) / 4000
    k = EpiBranch._CalendarScaledKernel(Exponential(4000.0), calendar, 0.0)
    @test -logccdf(k, 5000.0) ≈ exact(5000.0) rtol = 1.0e-6
    @test -logccdf(k, 4000.25) ≈ exact(4000.25) rtol = 1.0e-6
    closed = EpiBranch._CalendarScaledKernel(
        HazardKernel(t -> 1 / 4000; upper = 6000.0), calendar, 0.0
    )
    @test -logccdf(closed, 5000.0) ≈ exact(5000.0) rtol = 1.0e-6
    @test invlogccdf(closed, -exact(4800.0)) ≈ 4800.0 rtol = 1.0e-6
    @test invlogccdf(closed, -exact(4000.25)) ≈ 4000.25 rtol = 1.0e-6
end

@testset "A function calendar states its shortest feature through resolution" begin
    narrow(t) = 20 <= t < 20.02 ? 100.0 : 0.5
    fine_calendar = Smooth(narrow; resolution = 0.01)
    total = 0.5 * 30 + 99.5 * 0.02
    @test EpiBranch.calendar_resolution(narrow) == 1.0
    @test EpiBranch.calendar_resolution(fine_calendar) == 0.01
    @test_throws ArgumentError Smooth(narrow; resolution = 0.0)
    fine = EpiBranch._CalendarScaledKernel(HazardKernel(t -> 1.0; upper = 40.0), fine_calendar, 0.0)
    @test -logccdf(fine, 30.0) ≈ total rtol = 1.0e-3
    @test invlogccdf(fine, -total) ≈ 30.0 rtol = 1.0e-3
    # A declared bound does not settle an unending window, because the
    # calendar may fade to zero or the hazard resume after a gap.
    bounded = EpiBranch._CalendarScaledKernel(
        Exponential(1.0), Smooth(narrow; resolution = 0.01, bound = 100.0), 0.0
    )
    @test_throws ArgumentError invlogccdf(bounded, -total)
    gap = EpiBranch._CalendarScaledKernel(
        Exponential(1.0), Smooth(t -> 2 <= t < 3.5 ? 0.0 : 1.0; bound = 1.0), 0.0
    )
    @test_throws ArgumentError invlogccdf(gap, -4.0)
    decaying = EpiBranch._CalendarScaledKernel(
        Exponential(1.0), Smooth(t -> exp(-t); bound = 1.0), 0.0
    )
    @test_throws ArgumentError invlogccdf(decaying, -2.0)
    # A window end handles the same gap.
    gap_closed = EpiBranch._CalendarScaledKernel(
        HazardKernel(t -> 1.0; upper = 50.0), Smooth(t -> 2 <= t < 3.5 ? 0.0 : 1.0; bound = 1.0), 0.0
    )
    @test invlogccdf(gap_closed, -4.0) ≈ 5.5
    # A gapped `HazardKernel` with a finite `upper` runs on past the gap.
    gapped = HazardKernel(t -> (t < 1 || t > 5) ? 1.0 : 0.0; upper = 20.0)
    @test invlogccdf(gapped, -3.0) ≈ 7.0
    # A plain function and `Smooth` with the default resolution agree.
    plain = EpiBranch._CalendarScaledKernel(Exponential(1.0), narrow, 0.0)
    default = EpiBranch._CalendarScaledKernel(Exponential(1.0), Smooth(narrow), 0.0)
    @test -logccdf(plain, 10.0) == -logccdf(default, 10.0)
end

@testset "A function calendar with no window end or bound on the remaining hazard is refused" begin
    calendar(t) = exp(-t)
    k = EpiBranch._CalendarScaledKernel(Exponential(1.0), calendar, 0.0)
    @test_throws ArgumentError invlogccdf(k, -2.0)
    # A window end settles it.
    closed = EpiBranch._CalendarScaledKernel(HazardKernel(t -> 1.0; upper = 50.0), calendar, 0.0)
    @test invlogccdf(closed, -2.0) == Inf
    @test invlogccdf(closed, -0.5) ≈ log(2)
    # A `HazardKernel` with neither `upper` nor `remaining` throws whatever the
    # draw, whether its hazard decays to zero or only thins out.
    for hazard in (t -> exp(-t), t -> 1 / (1 + t)^2), lp in (-0.01, -2.0)
        @test_throws ArgumentError invlogccdf(HazardKernel(hazard), lp)
    end
    @test invlogccdf(HazardKernel(t -> exp(-t); upper = 50.0), -2.0) == Inf
    @test invlogccdf(HazardKernel(t -> exp(-t); remaining = t -> exp(-t)), -2.0) == Inf
    # The same holds under a function calendar with no window end.
    scaled = EpiBranch._CalendarScaledKernel(
        HazardKernel(t -> t < 5 ? 1.0 : 0.0), t -> 1 + 0.5sin(t), 0.0
    )
    for lp in (-1.0, -6.0)
        @test_throws ArgumentError invlogccdf(scaled, lp)
    end
    ended = EpiBranch._CalendarScaledKernel(
        HazardKernel(t -> t < 5 ? 1.0 : 0.0; upper = 20.0), t -> 1 + 0.5sin(t), 0.0
    )
    total = 5 + 0.5 * (1 - cos(5.0))
    @test invlogccdf(ended, -(total + 1)) == Inf
    t = invlogccdf(ended, -1.0)
    @test t + 0.5 * (1 - cos(t)) ≈ 1.0 atol = 1.0e-6
end

@testset "A function calendar costs little over a long window" begin
    calendar(t) = 1.0 + 0.5 * sin(t)
    k = EpiBranch._CalendarScaledKernel(HazardKernel(t -> 1.0e-5; upper = 1.0e5), calendar, 0.0)
    logccdf(k, 1.0e5)
    @test @elapsed(logccdf(k, 1.0e5)) < 5.0
end

@testset "A window end lets a function calendar invert" begin
    calendar(t) = 1.0 + 0.5 * sin(t)
    open_ended = EpiBranch._CalendarScaledKernel(Exponential(1.0), calendar, 0.0)
    @test_throws ArgumentError invlogccdf(open_ended, -1.0)
    ended = EpiBranch._within_window(open_ended, 20.0)
    t = invlogccdf(ended, -1.0)
    @test t + 0.5 * (1 - cos(t)) ≈ 1.0 atol = 1.0e-6
    @test invlogccdf(ended, -100.0) == Inf
    # A shorter window takes precedence; a longer one does not extend it.
    @test EpiBranch._within_window(ended, 30.0).window == 20.0
    @test EpiBranch._within_window(ended, 3.0).window == 3.0
    @test EpiBranch._within_window(Exponential(1.0), 3.0) == Exponential(1.0)

    # `Seasonal` repeats. A constant hazard then reaches any target without a window end.
    seasonal = Seasonal(; amplitude = 0.5, peak_day = 0.0, period = 20.0)
    recurring = EpiBranch._CalendarScaledKernel(Exponential(1.0), seasonal, 0.0)
    for target in (0.5, 5.0, 60.0)
        t = invlogccdf(recurring, -target)
        @test isfinite(t)
        @test -logccdf(recurring, t) ≈ target rtol = 1.0e-6
    end
end

@testset "Seasonal reaches any target over a standard distribution, with no window end" begin
    seasonal = Seasonal(; amplitude = 0.5, peak_day = 3.0, period = 20.0)
    # A midpoint sum over fine steps of the hazard times the multiplier, a reference
    # that shares no code with the quadrature.
    function reference(profile, t)
        n = 200_000
        h = t / n
        return sum(
            (pdf(profile, (i - 0.5) * h) / ccdf(profile, (i - 0.5) * h)) *
                EpiBranch.calendar_multiplier(seasonal, (i - 0.5) * h) for i in 1:n
        ) * h
    end
    for profile in (LogNormal(1.6, 0.5), Gamma(2.0, 3.0), Weibull(0.5, 4.0), Exponential(4.0))
        kernel = EpiBranch._CalendarScaledKernel(profile, seasonal, 0.0)
        for target in (0.3, 3.0, 8.0)
            t = invlogccdf(kernel, -target)
            @test isfinite(t)
            @test reference(profile, t) ≈ target rtol = 1.0e-3
        end
    end
end

@testset "Smooth minimum ends the search without a window end" begin
    wave(t) = 1.0 + 0.5 * sin(t)
    @test EpiBranch.calendar_minimum(Smooth(wave)) === nothing
    @test EpiBranch.calendar_minimum(Smooth(wave; minimum = 0.5)) == 0.5
    @test EpiBranch.calendar_minimum(wave) === nothing
    @test EpiBranch.calendar_minimum(Seasonal(; amplitude = 0.25, peak_day = 0.0)) == 0.75
    @test_throws ArgumentError Smooth(wave; minimum = -1.0)
    for profile in (LogNormal(1.6, 0.5), Gamma(2.0, 3.0), Exponential(4.0))
        kernel = EpiBranch._CalendarScaledKernel(profile, Smooth(wave; minimum = 0.5), 0.0)
        for target in (0.3, 3.0, 8.0)
            t = invlogccdf(kernel, -target)
            @test isfinite(t)
            @test -logccdf(kernel, t) ≈ target rtol = 1.0e-5
        end
    end
    # The declared minimum ends the search: the draw is no later than where the
    # profile alone reaches the target over the minimum.
    kernel = EpiBranch._CalendarScaledKernel(Exponential(4.0), Smooth(wave; minimum = 0.5), 0.0)
    @test invlogccdf(kernel, -3.0) <= 3.0 * 4.0 / 0.5
    # A plain function, or a zero minimum, still needs a window end; the error names `Smooth`.
    for calendar in (wave, Smooth(wave), Smooth(wave; minimum = 0.0))
        open_ended = EpiBranch._CalendarScaledKernel(LogNormal(1.6, 0.5), calendar, 0.0)
        @test_throws "Smooth(f; minimum" invlogccdf(open_ended, -1.0)
    end
end

@testset "A calendar runs on homogeneous, network and household models" begin
    adjacency = [[2, 3], [1, 3], [1, 2, 4], [3, 5], [4]]
    recovery = [Transition(:recovered; from = :infection, delay = 3.0, terminal = true)]
    seasonal = Seasonal(; amplitude = 0.5, peak_day = 0.0, period = 20.0)
    wave(t) = 1.0 + 0.5 * cos(2π * t / 20.0)
    builders = (
        homogeneous = c -> HomogeneousProcess(;
            transmission_rate = 0.5, calendar = c, population_size = 5
        ),
        network = c -> NetworkProcess(adjacency, Exponential(2.0); calendar = c),
        household = c -> HouseholdProcess([5], Exponential(2.0); calendar = c),
    )
    attacked(model, rng; kwargs...) = count(
        is_infected,
        simulate(model; initial_cases = [1], rng, kwargs...).individuals
    )
    for (name, build) in pairs(builders), calendar in (seasonal, wave)
        # With recovery the window ends, for either calendar.
        model = ModelSpec(build(calendar); progression = recovery)
        @test 1 <= attacked(model, StableRNG(1)) <= 5
        # Without recovery `Seasonal` still runs. A plain function throws unless a
        # time limit ends the window, as on mass action.
        open_model = ModelSpec(build(calendar))
        if calendar === seasonal
            @test 1 <= attacked(open_model, StableRNG(1); max_time = 30.0) <= 5
        elseif name === :homogeneous
            @test 1 <= attacked(open_model, StableRNG(1); max_time = 30.0) <= 5
            @test_throws ArgumentError attacked(open_model, StableRNG(1))
        else
            @test_throws ArgumentError attacked(open_model, StableRNG(1); max_time = 30.0)
        end
    end
end

@testset "A function calendar under a window end matches the model without one" begin
    adjacency = [[2, 3], [1, 3], [1, 2, 4], [3, 5], [4]]
    recovery = [Transition(:recovered; from = :infection, delay = 3.0, terminal = true)]
    reps = 400
    attacked(process, seed) = count(
        is_infected,
        simulate(
            ModelSpec(process; progression = recovery);
            initial_cases = [1], rng = StableRNG(seed)
        ).individuals
    )
    for build in (
            c -> NetworkProcess(adjacency, Exponential(2.0); calendar = c),
            c -> HouseholdProcess([5], Exponential(2.0); calendar = c),
        )
        with_calendar = [attacked(build(t -> 1.0), s) for s in 1:reps]
        without = [attacked(build(nothing), s) for s in 10_000 .+ (1:reps)]
        se = sqrt(var(with_calendar) / reps + var(without) / reps)
        @test abs(mean(with_calendar) - mean(without)) < 4 * se
    end
end

@testset "BranchingProcess and observed cases run under a calendar with no window end" begin
    recovery = [Transition(:recovered; from = :infection, delay = 3.0, terminal = true)]
    seasonal = Seasonal(; amplitude = 0.5, peak_day = 10.0, period = 20.0)
    smooth = Smooth(t -> 1.0 + 0.5 * sin(t / 10); minimum = 0.5)
    cases = DataFrame(id = [1, 2], parent_id = [missing, 1], infection_time = [0.0, 2.0])
    for generation_time in (LogNormal(1.6, 0.5), Exponential(5.0)), calendar in (seasonal, smooth)
        model = BranchingProcess(Poisson(1.2), generation_time; calendar)
        for spec in (ModelSpec(model), ModelSpec(model; progression = recovery))
            state = simulate(spec; max_time = 60.0, max_cases = 200, rng = StableRNG(1))
            @test state.cumulative_cases >= 1
            @test all(i.infection_time <= 60.0 for i in individuals(state) if is_infected(i))
            observed = state_from_cases(spec, cases; now = 5.0, rng = StableRNG(2))
            simulate(spec, observed; max_time = 60.0, rng = StableRNG(3))
            @test observed.cumulative_cases >= 2
        end
    end
    # A plain function has neither a window end nor a minimum.
    model = BranchingProcess(Poisson(1.2), LogNormal(1.6, 0.5); calendar = t -> 1.0)
    @test_throws ArgumentError simulate(ModelSpec(model); max_time = 60.0, rng = StableRNG(1))
end
