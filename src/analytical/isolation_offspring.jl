# ── Isolation's analytic offspring effect ─────────────────────────────
#
# A case isolated at time T after infection keeps a secondary case due at
# time t with probability 1 for t < T, `post_isolation_transmission` (ε) for
# T <= t < T + duration (D), and 1 again after release at T + D. Averaged
# over the contact-interval distribution this is
# p(T) = F_g(T) + ε(F_g(T + D) - F_g(T)) + (1 - F_g(T + D)), which reduces to
# F_g(T) for perfect, unending isolation and to F_g(T) + ε(1 - F_g(T)) when D
# is infinite. A case never isolated at all (ineligible, or tests negative)
# keeps every secondary case, the same as T = Inf.
#
# Each case's own T is its own incubation period plus its own
# onset-to-isolation delay, both drawn independently, so the offspring
# generating function is the expectation of G(1 - p(T)(1 - s)) over cases: a
# mixture with no simpler closed form in general (a negative binomial only
# when every case shares the same p), computed here by numerical integration
# over the incubation period and the delay.

# A fixed value stands for itself; a distribution's mean is exact here
# because each use (test_sensitivity, prob_asymptomatic) only ever enters a
# Bernoulli draw's marginal probability, which is linear in it. A function of
# the individual has no fixed value to read without simulating.
_closed_form_value(x::Real) = float(x)
_closed_form_value(d::Distribution) = float(mean(d))
function _closed_form_value(x)
    return _refuse(
        "An analytic offspring effect needs a number or a distribution here, " *
            "not a function of the individual; simulate instead."
    )
end

# Fraction of cases that can be isolated through self-reporting at all
# (ignoring ContactTracing's own pathway, which has no closed form). An
# asymptomatic case has no onset time under either built-in eligibility rule,
# so `AllCases`' extra reach over `SymptomaticOnly` — eligibility for a case
# with no symptoms — never actually isolates one: `resolve_individual!`'s
# self-report time is `onset + delay`, `NaN` once `onset` is, so it never
# clears `isfinite(final)`. Both rules therefore have the same closed form, in
# the fraction of cases with an onset time at all. A custom rule's own
# reach is not knowable in general without simulating.
_eligible_fraction(::Union{SymptomaticOnly, AllCases}, prob_asymptomatic) =
    1.0 - _closed_form_value(prob_asymptomatic)
function _eligible_fraction(elig::IsolationEligibility, prob_asymptomatic)
    return _refuse(
        "Isolation's analytic effect only covers SymptomaticOnly and AllCases " *
            "eligibility (got $(typeof(elig))); simulate instead."
    )
end

# Share of cases with no onset time: `prob_asymptomatic` plus the share that
# each intervention declares through `analytic_asymptomatic_share`. Combining
# two such shares is not exact, so at most one intervention may have a
# non-zero share.
function _asymptomatic_among_cases(prob_asymptomatic, ivs)
    pa = _closed_form_value(prob_asymptomatic)
    shares = filter(!iszero, [_declared_share(iv) for iv in ivs])
    length(shares) <= 1 || _refuse(
        "Isolation's analytic effect covers at most one intervention that makes " *
            "cases asymptomatic (`analytic_asymptomatic_share`); simulate instead."
    )
    return pa + (1.0 - pa) * sum(shares; init = 0.0)
end

function _declared_share(iv)
    share = analytic_asymptomatic_share(iv)
    share === nothing && _refuse(
        "$(typeof(iv)) has no closed-form share of asymptomatic cases (its " *
            "`analytic_asymptomatic_share` returned `nothing`), so Isolation's " *
            "analytic effect cannot account for it; simulate instead."
    )
    return share
end

# `duration` enters the keep-probability nonlinearly (through F_g(T + D)), so
# unlike `test_sensitivity` and `prob_asymptomatic` above, its mean would not
# give an exact answer: it must be a fixed value.
_isolation_duration(D::Real) = float(D)
function _isolation_duration(D)
    return _refuse(
        "Isolation's analytic effect needs a fixed `duration` (a number, or " *
            "`Inf`), not a distribution or a function; simulate instead."
    )
end

# The `onset_law` of the single attribute in `attributes` that defines one,
# or `nothing` if none does.
_onset_law(attrs::Union{Tuple, AbstractVector}) = _onset_law_of(attrs)
_onset_law(::NoAttributes) = nothing
_onset_law(attr) = onset_law(attr)
function _onset_law_of(attrs)
    laws = filter(!isnothing, map(onset_law, attrs))
    isempty(laws) && return nothing
    length(laws) == 1 || _refuse(
        "Isolation's analytic effect needs exactly one attribute that defines " *
            "`onset_law`; this model has $(length(laws))"
    )
    return only(laws)
end

# The incubation period that a closed form reads directly. A function of the
# individual has no distribution to integrate over, and the error here names
# that cause.
function _closed_form_incubation(cp, what)
    inc = cp.incubation_period
    inc isa Union{Real, Distribution} && return inc
    return _refuse(
        "$what reads the incubation period directly and needs a number or " *
            "a distribution, not a function of the individual (got $(typeof(inc))); " *
            "simulate instead."
    )
end

# Expectation of `f` over a fixed value, over a continuous distribution or a
# discrete-nonparametric one (`_mixture_expectation`, shared with
# `ClusterMixed`'s chain-level mixing, and correct for an arbitrary, possibly
# non-integer or non-contiguous support), over a point mass, or over any other
# discrete distribution by summing its series (`_series_range`, shared with
# the offspring laws' own mean and PGF, which assumes a contiguous integer
# support starting at `minimum(d)` — true of a count-valued law such as
# `Poisson` or `Geometric` but not of `Dirac`, whose single value need not be
# an integer, so that case is its own method rather than going through the
# series). Isolation's own random quantities — the incubation period, and the
# delay when given as a distribution — are one of these in every documented
# use, `Dirac` (the idiom for a fixed-but-distribution-typed delay) included.
_closed_form_expectation(x::Real, f) = f(x)
_closed_form_expectation(d::ContinuousUnivariateDistribution, f) = _mixture_expectation(f, d)
_closed_form_expectation(d::DiscreteNonParametric, f) = _mixture_expectation(f, d)
_closed_form_expectation(d::Dirac, f) = f(d.value)
function _closed_form_expectation(d::DiscreteUnivariateDistribution, f)
    lo, hi = _series_range(d)
    return sum(pdf(d, x) * f(x) for x in lo:hi)
end
function _closed_form_expectation(x, f)
    return _refuse(
        "Isolation's analytic effect needs a number or a distribution here, " *
            "not a function of the individual; simulate instead."
    )
end

# The generation-time distribution's CDF for a case with incubation period
# `a`: `get_generation_time` already dispatches a fixed distribution, a
# function of the individual (as `incubation_linked_generation_time` is), and
# `NoGenerationTime()`, so a minimal probe individual with that incubation
# period is all this needs.
function _isolation_gen_time_cdf(kernel, a)
    probe = Individual(; id = 1, infection_time = 0.0, state = Dict(:onset_time => a))
    gt = _probing_closed_form() ? _probe_generation_time(kernel, probe) :
        get_generation_time(kernel, probe)
    gt isa NoGenerationTime && _refuse(
        "Isolation's analytic effect needs a generation-time distribution; " *
            "this model has none."
    )
    return t -> _cdf_left(gt, t)
end

# The probe case holds only an onset, so a generation-time function can fail on it
# and work on every simulated case. Simulation raises any error on a real case.
@noinline function _probe_generation_time(kernel, probe)
    return try
        get_generation_time(kernel, probe)
    catch err
        err isa InterruptException && rethrow()
        _refuse("The generation time failed on a probe case: $(sprint(showerror, err))")
    end
end

# P(G < t): differs from `cdf` only at point masses.
_cdf_left(d::ContinuousUnivariateDistribution, t) = cdf(d, t)
# A censored law has atoms at its bounds. Inside the bounds, use the left
# limit of the uncensored law.
function _cdf_left(d::Distributions.Censored, t)
    lo = something(d.lower, -Inf)
    hi = something(d.upper, Inf)
    t <= lo && return 0.0
    t > hi && return 1.0
    return _cdf_left(d.uncensored, t)
end
_cdf_left(d::Dirac, t) = float(d.value < t)
_cdf_left(d::DiscreteNonParametric, t) = sum(p for (x, p) in zip(support(d), probs(d)) if x < t; init = 0.0)
_cdf_left(d::DiscreteUnivariateDistribution, t) = cdf(d, ceil(t) - 1)
function _cdf_left(d::AbstractMixtureModel, t)
    return sum(w * _cdf_left(c, t) for (w, c) in zip(probs(d), components(d)))
end
# A law with an unknown left limit could have an atom at `t`, where `cdf`
# would be silently wrong. It raises an error instead.
function _cdf_left(d, t)
    return _refuse(
        "Isolation's analytic effect cannot take the left limit of the " *
            "cdf for a generation time of type $(typeof(d))."
    )
end

# The probability that a secondary case otherwise due at time `T` after
# infection still happens, given the generation-time CDF `Fg` (for this
# case's own incubation period), leaky transmission `ε` and `duration` `D`.
function _isolation_keep_probability(Fg, ε::Real, D::Real, T::Real)
    FgT = Fg(T)
    isfinite(D) || return FgT + ε * (1.0 - FgT)
    FgTD = Fg(T + D)
    return FgT + ε * (FgTD - FgT) + (1.0 - FgTD)
end

"""
    analytic_offspring_effect(iso::Isolation, offspring::DiscreteUnivariateDistribution, spec)

The offspring law under isolation: a case drawn from `offspring`, thinned by
the probability that each of its secondary cases still happens (see the
comment above this method for the formula), averaged over `spec`'s incubation
period and this isolation's own `delay`, and over whether
the case is isolated at all (`eligibility` and `test_sensitivity`). Returns a
[`GeneratingFunctionOffspring`](@ref).

Needs `spec`'s `attributes` to include [`clinical_presentation`](@ref) and its
process to have a generation-time distribution; `duration` must be a fixed
number (or `Inf`), `delay`, `test_sensitivity` and `post_isolation_transmission` each a
number or a distribution, and `eligibility` [`SymptomaticOnly`](@ref) or
[`AllCases`](@ref), and `trigger` [`AfterSymptomOnset`](@ref). Anything else has no closed form here, and the generic
default throws, pointing at simulation instead.
"""
function analytic_offspring_effect(
        iso::Isolation, offspring::DiscreteUnivariateDistribution, spec
    )
    cp = _onset_law(attributes(spec))
    cp === nothing && _refuse(
        "Isolation's analytic effect needs the incubation period, from " *
            "attributes = clinical_presentation(...); simulate instead."
    )
    kernel = _single_kernel(spec)
    _single_calendar(spec) === nothing || _refuse(
        "Isolation's analytic effect reads the window's generation time " *
            "directly and is not aware of a calendar scaling it; simulate a " *
            "model that needs one instead."
    )
    iso.trigger isa AfterSymptomOnset || _refuse(
        "Isolation's analytic effect assumes isolation after symptom onset; " *
            "simulate a model with another trigger instead."
    )
    incubation = _closed_form_incubation(cp, "Isolation's analytic effect")
    delay = iso.delay
    leak = iso.post_isolation_transmission
    D = _isolation_duration(iso.duration)
    q = _eligible_fraction(
        iso.eligibility, _asymptomatic_among_cases(cp.prob_asymptomatic, interventions(spec))
    ) *
        _closed_form_value(iso.test_sensitivity)

    # The keep probability for a case whose incubation period is `a` and
    # onset-to-isolation delay is `b`, isolation time T = a + b after
    # infection.
    keep_probability(a, b, ε) =
        _isolation_keep_probability(_isolation_gen_time_cdf(kernel, a), ε, D, a + b)

    # An unisolated case keeps every secondary case, `keep = 1`.
    expect_keep(f) = (1.0 - q) * f(1.0) + q * _closed_form_expectation(
        incubation,
        a -> _closed_form_expectation(
            delay, b -> _closed_form_expectation(leak, ε -> f(keep_probability(a, b, ε)))
        )
    )
    return _thinned_offspring(offspring, expect_keep)
end
