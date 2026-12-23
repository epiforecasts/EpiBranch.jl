# ── Moments of an incidence time series ──────────────────────────────
#
# The mean and covariance of the incidence time series a branching process
# produces, in the spirit of Boudreau and St-Onge's calendar-time branching
# process (arXiv:2610.17138): advance the probability generating function one
# time step at a time, with one auxiliary variable per step, then read
# the mean and covariance of the step counts off the cumulant generating
# function (the log of that PGF).
#
# One individual infected at step k (1 ≤ k ≤ n, the last observed step)
# contributes u_k for itself, plus the PGF of its offspring's own
# contributions, each landing at step k + j (j ≥ 0) with probability w_j from
# the discretised generation-time distribution:
#
#   Ψ_k(u) = u_k · f(Σ_{j≥0} w_j · Ψ_{k+j}(u)),   Ψ_m(u) ≡ 1 for m > n
#
# (`Ψ_m ≡ 1` beyond the horizon marginalises out what is not observed.) The
# j = 0 term covers offspring infected in the step of their infector. Ψ_k
# therefore appears on both sides and is found by fixed-point iteration. The
# `n_initial` index cases at step 0 are not themselves observed, so their shared
# PGF drops the `u_0` factor, Ψ_0(u) = f(Σ_{j≥0} w_j · Ψ_j(u)), and their
# own offspring follow the same rule. Because they
# act independently the whole series has cumulant generating function
# K(u) = log G(u) = n_initial · log Ψ_0(u).
#
# Under-reporting replaces the `u_k` an individual contributes for itself
# with its report: none with probability 1 - ρ, otherwise one at step k + l
# with probability d[l] from the discretised infection-to-report delay,
#
#   r_k(u) = 1 - ρ + ρ · Σ_l d[l] · U_{k+l},   U_m = u_m for 1 ≤ m ≤ n, else 1,
#
# so Ψ_k(u) = r_k(u) · f(Σ_j w_j · Ψ_{k+j}(u)) and Ψ_0 takes the factor
# r_0 too: a seed's own report, delayed into an observed step, is counted
# like anyone else's. With ρ = 1 and no delay, r_k = u_k and r_0 = 1, the
# recursion above. Differentiating the composition at u = 1 gives the mean
# and covariance of the step counts:
#
#   mean[t]        = ∂K/∂u_t
#   cov[t, t']     = ∂²K/∂u_t∂u_t' + δ_tt' · mean[t]
#
# the usual bridge from a probability generating function's factorial
# moments to ordinary ones. `ForwardDiff` takes those derivatives (through
# `_gradient_and_hessian`, defined by the extension that loads with it); `K` is
# written generically in its argument's element type so a `Dual` offspring
# or generation-time parameter still differentiates (nested automatic
# differentiation), the same contract `_chain_length_ll_pgf` keeps for the
# chain-length likelihood.

# With `substeps` = s > 1 the same recursion runs on a grid of s sub-steps per
# step: lags, the index cases and the report delay are in sub-steps, and all the
# sub-steps of observed step k share the variable u_k.
#
# Cumulative distribution of the step lag between two events when the first
# falls uniformly within its step and the second is that event plus a delay
# with distribution `delay`: the lag is at most `l` steps with probability equal
# to the mean of the cdf of the delay over the sub-step `(l, l + 1) / substeps`. Cases
# are infected throughout a step. Binning the delay directly onto
# `(l - 1, l]` would overstate the realised lag by half a step.
# Lags are counted in sub-steps of width `1 / substeps`.
function _step_lag_cdf(delay::Distribution, substeps::Integer = 1; kwargs...)
    return l -> _mean_over(t -> _profile_cdf(delay, t), l / substeps, (l + 1) / substeps)
end

# Mean of `f` over `[a, b]` by Gauss-Legendre on panels that shrink towards `a`,
# where a cdf can be least smooth (a Gamma with shape below one, or a truncated
# law, starts there). The rule is fixed because the rule cache of `quadgk` has a
# try/catch that Mooncake cannot differentiate.
const _GL_NODES, _GL_WEIGHTS = QuadGK.gauss(Float64, 8)
const _PANEL_EDGES = [0.0; [2.0^-k for k in 12:-1:0]]

function _mean_over(f, a::Real, b::Real)
    h = b - a
    total = zero(f(a))
    for i in 1:(length(_PANEL_EDGES) - 1)
        lo = a + h * _PANEL_EDGES[i]
        half = h * (_PANEL_EDGES[i + 1] - _PANEL_EDGES[i]) / 2
        mid = lo + half
        for j in eachindex(_GL_NODES)
            total += _GL_WEIGHTS[j] * half * f(mid + half * _GL_NODES[j])
        end
    end
    return total / h
end

# A discrete law is a mixture of point masses, and the cdf of each jumps at the step
# boundaries where the censored cdf is evaluated. The lag cdf is therefore written
# out per atom. An atom of `c` sub-steps from a uniform start ends in sub-step
# `floor(c)` or the next, the next with probability equal to the fractional part of `c`.
function _step_lag_cdf(
        delay::DiscreteUnivariateDistribution, substeps::Integer = 1;
        tol::Real = 1.0e-8, max_lag::Int = 10_000
    )
    x, p = _atoms(delay; tol, max_x = max_lag / substeps)
    return l -> sum(p[i] * clamp(l + 1 - substeps * x[i], 0.0, 1.0) for i in eachindex(x))
end

# The atoms of a discrete law and their probabilities. An unbounded support is
# cut where less than `tol` of the mass remains, and every support is cut at
# `max_x` steps, as the continuous path is cut at `max_lag`.
function _atoms(
        delay::Union{Dirac, DiscreteNonParametric}; max_x::Real = Inf, check::Bool = true,
        kwargs...
    )
    keep = findall(<=(max_x), support(delay))
    check && _check_atoms_kept(keep)
    x = support(delay)[keep]
    return x, [pdf(delay, xi) for xi in x]
end
# A component lying wholly beyond `max_x` is dropped like any other mass beyond it;
# only a mixture with nothing left is an error.
function _atoms(delay::UnivariateMixture{Discrete}; check::Bool = true, kwargs...)
    parts = [_atoms(c; check = false, kwargs...) for c in components(delay)]
    w = probs(delay)
    x = reduce(vcat, [collect(first(q)) for q in parts])
    p = reduce(vcat, [w[i] .* last(parts[i]) for i in eachindex(parts)])
    check && _check_atoms_kept(x)
    return x, p
end
function _atoms(
        delay::DiscreteUnivariateDistribution; tol::Real = 1.0e-8, max_x::Real = Inf,
        check::Bool = true
    )
    unit_lattice = eltype(delay) <: Integer ||
        (delay isa LocationScale && delay.σ == 1 && eltype(delay.ρ) <: Integer)
    if !unit_lattice
        isfinite(maximum(delay)) || throw(
            ArgumentError(
                "cannot list the atoms of $delay: it is neither integer-valued nor " *
                    "of finite support"
            )
        )
        xs = collect(support(delay))
        return _atoms(DiscreteNonParametric(xs, [pdf(delay, xi) for xi in xs]); max_x, check)
    end
    # Accumulate the pmf to find the cut. A `quantile` bound would be
    # discontinuous in the parameters of the delay, which breaks differentiation.
    lo = minimum(delay)
    hi = min(maximum(delay), floor(max_x))
    lo <= hi || (check && _check_atoms_kept(Int[]))
    lo <= hi || return Int[], Float64[]
    # Counting with scalars and then building the arrays in one go avoids in-place mutation.
    n = 1
    cum = pdf(delay, lo)
    while lo + n <= hi && 1 - cum >= tol
        cum += pdf(delay, lo + n)
        n += 1
    end
    x = [lo + k for k in 0:(n - 1)]
    return x, [pdf(delay, xi) for xi in x]
end

function _check_atoms_kept(kept)
    isempty(kept) && throw(
        ArgumentError(
            "all of the mass of the discrete distribution lies beyond max_lag, " *
                "so there is nothing to bin; increase max_lag"
        )
    )
    return nothing
end

# Separate from `_bin_cdf`: the logging macro's try/catch stops Mooncake.
function _warn_truncated(what, tol, max_lag)
    @warn "The $what has more than $tol of its mass above a lag of " *
        "$max_lag steps, so the discretised pmf is truncated there." maxlog = 1
    return nothing
end

# Bin the step-lag cumulative distribution `H` onto the integer lags
# `first_lag`, `first_lag + 1`, ...: the first entry is `H(first_lag) - base`,
# where `base` is the mass below `first_lag` that the lags cannot represent,
# then each `H(l) - H(l - 1)`. Stops once the remaining tail is below `tol`,
# then renormalises away that negligible truncation and the dropped `base`.
# `what` names the distribution in the truncation warning.
function _bin_cdf(
        H, first_lag::Integer, tol::Real, max_lag::Int, what::AbstractString;
        base::Real = 0.0
    )
    lag = first_lag
    c = H(lag)
    p = [c - base]
    while !(1 - c < tol)
        if lag >= max_lag
            _warn_truncated(what, tol, max_lag)
            break
        end
        lag += 1
        c_prev = c
        c = H(lag)
        push!(p, c - c_prev)
    end
    s = sum(p)
    s > 0 || throw(ArgumentError("the $what has no mass on the lags binned"))
    return p ./ s
end

# Discretised generation-time pmf over lag 0, 1, 2, ...: `w[l + 1]` is the
# probability that an infectee's step is `l` steps after its infector's, with
# the infector infected uniformly within its step (see `_step_lag_cdf`). Lag 0
# covers infectees in the same step as their infector. It matters when the
# generation time is short compared with a step: dropping it would attribute
# those infections to later steps and overstate R.
function _discretize_generation_interval(
        generation_time::Distribution; tol::Real = 1.0e-8, max_lag::Int = 10_000,
        substeps::Integer = 1
    )
    H = _step_lag_cdf(generation_time, substeps; tol, max_lag)
    return _bin_cdf(H, 0, tol, max_lag, "generation-time distribution")
end

# Discretised infection-to-report delay pmf over lag 0, 1, 2, ...: `d[1]` is
# the probability of a report in the step of infection, and `d[l + 1]` that of
# one `l` steps later, with the infection uniform within its step as for the
# generation interval.
# `nothing` reports every case in the step it is infected, and a number is a
# fixed delay of that many steps.
_discretize_report_delay(::Nothing; kwargs...) = [1.0]
_discretize_report_delay(delay::Real; kwargs...) = _discretize_report_delay(Dirac(delay); kwargs...)
function _discretize_report_delay(
        delay::Distribution; tol::Real = 1.0e-8, max_lag::Int = 10_000,
        substeps::Integer = 1
    )
    minimum(delay) >= 0 || throw(ArgumentError("reporting_delay must be non-negative"))
    return _bin_cdf(_step_lag_cdf(delay, substeps; tol, max_lag), 0, tol, max_lag, "reporting delay")
end

# Pmf over sub-step lags of an event occurring `delay` after the start of a
# step: `p[l + 1]` is the probability that it falls `l` sub-steps later.
function _discretize_from_start(
        delay::Distribution, what::AbstractString; tol::Real = 1.0e-8,
        max_lag::Int = 10_000, substeps::Integer = 1
    )
    minimum(delay) >= 0 || throw(ArgumentError("$what must be non-negative"))
    H = l -> _profile_cdf(delay, (l + 1) / substeps)
    return _bin_cdf(H, 0, tol, max_lag, what)
end
function _discretize_from_start(
        delay::DiscreteUnivariateDistribution, what::AbstractString; tol::Real = 1.0e-8,
        max_lag::Int = 10_000, substeps::Integer = 1
    )
    minimum(delay) >= 0 || throw(ArgumentError("$what must be non-negative"))
    return _bin_discrete(delay, 0, what, tol, max_lag, substeps)
end
# Bin the atoms of a discrete law. Atoms beyond `max_lag` sub-steps are cut, with
# a warning if that drops `tol` of the mass or more, and the rest is renormalised
# as in `_bin_cdf`.
function _bin_discrete(d, shift, what, tol, max_lag, substeps)
    x, p = _atoms(d; tol, max_x = max_lag / substeps - shift)
    if 1 - sum(p) >= tol
        _warn_truncated(what, tol, max_lag)
        p = p ./ sum(p)
    end
    return _bin_atoms(x .+ shift, p, substeps)
end
# An atom exactly on a sub-step boundary belongs to the sub-step it starts.
function _bin_atoms(x, p, substeps::Integer)
    q = [floor(Int, substeps * xi) for xi in x]
    return [
        sum(p[i] for i in eachindex(q) if q[i] == l; init = zero(first(p)))
            for l in 0:maximum(q)
    ]
end
_discretize_from_start(delay::Real, what; kwargs...) =
    _discretize_from_start(Dirac(delay), what; kwargs...)
_discretize_from_start(::Nothing, what; kwargs...) = [1.0]

# Sub-step pmf of the sub-step an event falls in, `delay` after an index case
# infected at `seed_time` within step 0: the cdf of `floor(substeps * (S + X))`.
# A number shifts the delay.
function _discretize_seeded(
        delay, what::AbstractString, seed_time::Real; tol::Real = 1.0e-8,
        max_lag::Int = 10_000, substeps::Integer = 1
    )
    delay === nothing && return [1.0]
    d = delay isa Real ? Dirac(delay) : delay
    return _discretize_seeded(d, what, seed_time, tol, max_lag, substeps)
end
function _discretize_seeded(
        d::DiscreteUnivariateDistribution, what, seed_time, tol, max_lag, substeps
    )
    minimum(d) >= 0 || throw(ArgumentError("$what must be non-negative"))
    return _bin_discrete(d, seed_time, what, tol, max_lag, substeps)
end
function _discretize_seeded(d, what, seed_time, tol, max_lag, substeps)
    shifted = iszero(seed_time) ? d : d + seed_time
    return _discretize_from_start(shifted, what; tol, max_lag, substeps)
end
function _check_seed_time(seed_time::Real)
    0 <= seed_time < 1 || throw(ArgumentError("seed_time must be in [0, 1)"))
    return nothing
end
function _check_seed_time(seed_time::Distribution)
    (minimum(seed_time) >= 0 && maximum(seed_time) <= 1) ||
        throw(ArgumentError("seed_time must have support within [0, 1]"))
    return nothing
end

# How the index cases enter the recursion. A number gives the generation-time and
# report-delay pmfs binned from that time. A distribution gives the pmf over the
# sub-steps of step 0 in which the seed falls. An index case in sub-step σ is
# treated as any other case infected in that sub-step, placed uniformly within
# it. Its offspring and its report share that sub-step.
function _seed_pmfs(seed_time::Real, generation_time, reporting_delay; kwargs...)
    _check_seed_time(seed_time)
    return (
        _discretize_seeded(generation_time, "generation-time distribution", seed_time; kwargs...),
        _discretize_seeded(reporting_delay, "reporting delay", seed_time; kwargs...),
    )
end
function _seed_pmfs(
        seed_time::Distribution, generation_time, reporting_delay; substeps::Integer = 1,
        kwargs...
    )
    _check_seed_time(seed_time)
    c = [cdf(seed_time, σ / substeps) for σ in 0:substeps]
    return diff(c)
end

_seed_eltype(seed::Tuple) = promote_type(eltype(seed[1]), eltype(seed[2]))
_seed_eltype(seed::AbstractVector) = eltype(seed)

# The offspring law's own numeric element type, promoted with `eltype(u)` in
# `_incidence_log_pgf`. `Distributions.partype` gives this for any
# `Distribution`; a `GeneratingFunctionOffspring`'s `pgf` closure is opaque, so
# its own parameters (if any are duals under AD) must already return that
# type consistently and `Float64` is assumed here.
_offspring_partype(offspring::Distribution) = Distributions.partype(offspring)
_offspring_partype(::GeneratingFunctionOffspring) = Float64

# The size of the change between two iterates of the same-step fixed point,
# partial derivatives included; the `ForwardDiff.Dual` method is in
# `ext/EpiBranchForwardDiffExt.jl`.
_fixed_point_gap(a::Real, b::Real) = abs(a - b)

# The gradient and Hessian of `K` at `u`. The method lives in
# `ext/EpiBranchForwardDiffExt.jl`, so `ForwardDiff` stays optional for users
# who only simulate.
function _gradient_and_hessian(K, u)
    throw(
        ArgumentError(
            "incidence_moments differentiates " *
                "the generating function with ForwardDiff.jl; load it with " *
                "`using ForwardDiff`."
        )
    )
end

"""
    incidence_moments(offspring, generation_time::Distribution, n::Integer; n_initial = 1,
        reporting_probability = 1, reporting_delay = nothing, substeps = 1,
        seed_time = 0, tol = 1e-8, max_lag = 10_000)

Mean vector and covariance matrix of the incidence counts a branching process
produces at steps `1:n`, started by `n_initial` index cases at step 0, with
offspring law `offspring` (a `Poisson`, `NegativeBinomial`,
[`GeneratingFunctionOffspring`](@ref), or any other discrete distribution
`EpiBranch` knows the generating function of) and a `generation_time`
distribution giving the time from one case's infection to each of its
secondary infections, in the same unit as a step of `n` (so a weekly series
needs a generation time in weeks).

With `reporting_probability` below 1, each case is reported independently
with that probability, and the counts are of reported cases. A
`reporting_delay` (a distribution or a fixed number of steps, measured from
infection, in the same unit) dates each report that many steps after the
infection, so the counts are by report date; the index cases' own reports count
too once a delay moves them into an observed step. Both default to every
case counted in the step it is infected. The result is exact for
independent reporting, and `reporting_probability` can be differentiated
like the offspring parameters.

The index cases are infected at `seed_time` within step 0: a number in `[0, 1)`,
or a `Distribution` on `[0, 1]` for a spread of times. The default 0 is the start of
step 0, where [`simulate`](@ref) seeds them. `seed_time = Uniform(0, 1)` spreads
them uniformly over step 0. A distribution of seed times is an approximation: it is
mixed over the sub-step of step 0 the seed falls in, with the probability of each
sub-step as its weight. Within a sub-step the seed is placed uniformly, so the
result approaches simulation with seeds drawn from that distribution as `substeps`
grows, and is exact for a distribution uniform within each sub-step.

Offspring infected in the same step as their infector are kept, as are those
of the index cases. A generation time so short against the step, or an offspring
mean so large, that the expected number of infections within a step is
unbounded throws an `ArgumentError` asking for a shorter step.

By default a case is placed uniformly within its step, independently of when
its infector was infected. This is a poor approximation when the generation time
is short compared with a step: an infectee in the same step as its infector is
later in that step, so its own infectees are more likely to fall in the next.
With `substeps` above 1 the recursion runs on a grid of that many sub-steps per
step. The generation time and reporting delay are discretised on that grid, and
the index cases are seeded on that grid. The counts of the
sub-steps of a step are added up, so the shape of the result is unchanged. The
cost of each evaluation grows with `substeps`. Infector and infectee in the same
sub-step are kept, so the approximation improves as `substeps` increases.

A generation time or reporting delay that is a discrete law (a number, `Dirac`,
`DiscreteNonParametric`, `Poisson`, ...) is binned as [`simulate`](@ref) bins it: an event exactly on
a step boundary falls in the step it starts. At `substeps = 1` the result is exact for
delays on whole steps.

The generation time and reporting delay are discretised until less than `tol`
of their mass remains, up to `max_lag` steps. A distribution with more than
`tol` of its mass beyond `max_lag` is truncated there, with a warning.

Requires `using ForwardDiff` for the derivatives of the generating function.
The moments can themselves be differentiated, in forward mode or in reverse
mode with Mooncake or Enzyme.

Returns a `(mean, cov)` named tuple: `mean[t]` is the expected count at step
`t`, and `cov` is their `n × n` covariance matrix, both ignoring susceptible
depletion. Use it for a forecast, or to compare against simulated incidence
(`n_initial` simulated introductions, summed into steps of the same length).

# Examples

```julia
m = incidence_moments(NegBin(1.3, 0.5), LogNormal(1.6, 0.5), 20; n_initial = 3)
m.mean[end]
sqrt(m.cov[end, end])  # standard deviation of the last step's count
```
"""
function incidence_moments(
        offspring::Union{DiscreteUnivariateDistribution, GeneratingFunctionOffspring},
        generation_time::Distribution, n::Integer;
        n_initial::Real = 1, reporting_probability::Real = 1, reporting_delay = nothing,
        substeps::Integer = 1, seed_time::Union{Real, Distribution} = 0, tol::Real = 1.0e-8,
        max_lag::Int = 10_000
    )
    n >= 1 || throw(ArgumentError("n must be ≥ 1"))
    substeps >= 1 || throw(ArgumentError("substeps must be ≥ 1"))
    n_initial > 0 || throw(ArgumentError("n_initial must be positive"))
    0 < reporting_probability <= 1 ||
        throw(ArgumentError("reporting_probability must be in (0, 1]"))
    # `max_lag` counts steps, so the sub-step grid allows `substeps` times as many lags.
    w = _discretize_generation_interval(
        generation_time; tol, max_lag = max_lag * substeps, substeps
    )
    d = _discretize_report_delay(reporting_delay; tol, max_lag = max_lag * substeps, substeps)
    seed = _seed_pmfs(
        seed_time, generation_time, reporting_delay; tol, max_lag = max_lag * substeps, substeps
    )
    Toff = _offspring_partype(offspring)
    # The one-type case of the multi-type recursion.
    K(u) = _incidence_log_pgf(
        u, w, [s -> _pgf(offspring, s)], ones(1, 1), n, [n_initial], reporting_probability,
        d, Toff, substeps; seed
    )
    return _incidence_moments_from(K, n)
end

# `tail[l] = Σ_{l' ≥ l} p[l']`, with `tail[end] = 0`.
function _tail_sums(p::AbstractVector)
    tail = zeros(float(eltype(p)), length(p) + 1)
    for l in length(p):-1:1
        tail[l] = tail[l + 1] + p[l]
    end
    return tail
end

# ── Multi-type processes ──────────────────────────────────────────────
#
# A type-j case draws its total offspring from G_j = dist_fn(R_j) and gives
# each child type i with probability a[i, j] (see `multi_type.jl`), and each
# child independently lands w[l + 1] steps later (`w[1]` is the same step).
# Each type and step has its own auxiliary variable, so with
# B_i(k) = Σ_{l≥0} w[l + 1] · Ψ_{k+l, i},
#
#   Ψ_{k, j}(u) = r_{k, j}(u) · G_j(Σ_i a[i, j] · B_i(k)),
#
# r as in the single-type recursion but reading type j's own variables, and
# K(u) = Σ_j n_initial[j] · log Ψ_{0, j}(u). The variables are ordered step
# first, then type, as `vec` orders an n × m matrix.
#
# The single-type process is the one-type case, with `pgfs = [pgf]` and
# `alloc = ones(1, 1)`. `Tpar` is the offspring laws' own numeric element
# type (`Distributions.partype`, `Float64` for a `GeneratingFunctionOffspring`
# because its `pgf` closure is opaque): `Ψ`'s element type promotes `eltype(u)` with
# it, and with `ρ`'s, rather than taking `eltype(u)` alone, so a `Dual`
# offspring or reporting parameter composes correctly even while `u` is still
# the plain `Float64` ForwardDiff probes before perturbing it (nested
# automatic differentiation, as a `Dual` offspring under an outer AD call over
# R or k gives).
function _incidence_log_pgf(
        u::AbstractVector{T}, w::AbstractVector{<:Real}, pgfs::AbstractVector,
        alloc::AbstractMatrix{<:Real}, n::Integer, n_initial::AbstractVector{<:Real},
        ρ::Real, d::AbstractVector{<:Real}, ::Type{Tpar}, substeps::Integer = 1;
        seed::Union{Tuple, AbstractVector{<:Real}}, max_iter::Int = 100_000
    ) where {T <: Real, Tpar <: Real}
    m = length(pgfs)
    s = substeps
    N = n * s
    S = promote_type(
        T, eltype(w), eltype(d), eltype(alloc), Tpar, typeof(ρ), _seed_eltype(seed)
    )
    # Sub-step q belongs to observed step cld(q, s); every sub-step of a step
    # shares that step's variable, and sub-steps outside 1:n are not observed.
    function U(q, i)
        k = cld(q, s)
        return 1 <= k <= n ? S(u[k + (i - 1) * n]) : one(S)
    end
    # Lags beyond sub-step `N` contribute 1. The sums run over the lags inside
    # the horizon only. The mass beyond it comes from a precomputed tail sum,
    # `wtail[l] = Σ_{l' ≥ l} w[l']`.
    wtail = _tail_sums(w)
    dtail = _tail_sums(d)
    function report(q, i, dv = d, dt = dtail)
        r = zero(S)
        L = min(length(dv), N - q + 1)
        for l in 0:(L - 1)
            r += dv[l + 1] * U(q + l, i)
        end
        r += dt[L + 1]
        return 1 - ρ + ρ * r
    end
    # Ψ is kept for sub-steps 1 - s, ..., N: those of step 0 are the index cases'
    # own, and an unobserved infection there still has observed descendants.
    # Its slot is `q + s`.
    Ψ = Matrix{S}(undef, N + s, m)
    # Contribution of the later sub-steps to the offspring of a sub-step-`q` case.
    # Lags beyond the horizon contribute 1 each, through the precomputed tail sum.
    function later(q, i)
        b = zero(S)
        L = min(length(w) - 1, N - q)
        for l in 1:L
            b += w[l + 1] * Ψ[q + l + s, i]
        end
        return b + wtail[L + 2]
    end
    # Ψ_q depends on itself through the offspring infected in the same sub-step
    # (weight w[1]). It solves Ψ_{q,j} = r_{q,j} · G_j(Σ_i a[i,j] (w[1] Ψ_{q,i} + b_i))
    # by iteration from the value without same-sub-step offspring. The iteration
    # converges, derivatives included, if the expected same-sub-step offspring
    # of a case number fewer than one.
    # Plain loops: Enzyme fails on comprehensions and generator `sum`/`maximum`.
    function mix(v, j)
        t = zero(S)
        for i in 1:m
            t += alloc[i, j] * v[i]
        end
        return t
    end
    function solve_substep(q)
        b = Vector{S}(undef, m)
        r = Vector{S}(undef, m)
        x = Vector{S}(undef, m)
        for i in 1:m
            b[i] = later(q, i)
            r[i] = report(q, i)
        end
        for j in 1:m
            x[j] = r[j] * pgfs[j](mix(b, j))
        end
        w[1] > 0 || return x
        converged = false
        arg = Vector{S}(undef, m)
        for _ in 1:max_iter
            for i in 1:m
                arg[i] = w[1] * x[i] + b[i]
            end
            y = Vector{S}(undef, m)
            gap = 0.0
            for j in 1:m
                y[j] = r[j] * pgfs[j](mix(arg, j))
                gap = max(gap, _fixed_point_gap(y[j], x[j]))
            end
            x = y
            gap <= 1.0e-13 && (converged = true)
            converged && break
            # Stop if the derivatives diverge.
            gap < 1.0e12 || break
        end
        # The moments are read at u = 1, where the PGF of a finite count is 1.
        # A value below 1 means the iteration reached the extinction root of a
        # same-step cascade that is itself supercritical.
        if !converged || any(xj -> abs(_plain(xj) - 1) > 1.0e-6, x)
            throw(
                ArgumentError(
                    "the same-step offspring of a case do not converge: the " *
                        "generation time puts too much mass within a step for the " *
                        "offspring law, so the expected number of infections " *
                        "within a step is unbounded; use a shorter step."
                )
            )
        end
        return x
    end
    for q in N:-1:(1 - s)
        Ψ[q + s, :] = solve_substep(q)
    end
    K = zero(S)
    q0 = 1 - s
    if seed isa Tuple
        seed_w, seed_d = seed
        seed_wtail = _tail_sums(seed_w)
        seed_dtail = _tail_sums(seed_d)
        Lseed = min(length(seed_w) - 1, N - q0)
        bseed = Vector{S}(undef, m)
        for i in 1:m
            acc = zero(S)
            for l in 0:Lseed
                acc += seed_w[l + 1] * Ψ[q0 + l + s, i]
            end
            bseed[i] = acc + seed_wtail[Lseed + 2]
        end
        for j in 1:m
            iszero(n_initial[j]) && continue
            K += n_initial[j] * log(report(q0, j, seed_d, seed_dtail) * pgfs[j](mix(bseed, j)))
        end
    else
        # A seed in sub-step σ of step 0 is a case of slot `q0 + σ + s = 1 + σ`.
        for j in 1:m
            iszero(n_initial[j]) && continue
            g = zero(S)
            for σ in 1:s
                g += seed[σ] * Ψ[σ, j]
            end
            K += n_initial[j] * log(g)
        end
    end
    return K
end

function _incidence_log_pgf(
        u::AbstractVector, w::AbstractVector{<:Real}, o::MultiTypeOffspring,
        n::Integer, n_initial::AbstractVector{<:Real}, ρ::Real, d::AbstractVector{<:Real},
        substeps::Integer = 1; seed::Union{Tuple, AbstractVector{<:Real}}
    )
    laws = _total_count_laws(o)
    Tpar = promote_type(
        eltype(o.R_by_type), map(Distributions.partype, laws)...
    )
    pgfs = [s -> _pgf(law, s) for law in laws]
    return _incidence_log_pgf(u, w, pgfs, o.alloc_probs, n, n_initial, ρ, d, Tpar, substeps; seed)
end

# Mean and covariance from the cumulant generating function `K` of `N` step
# variables, by the factorial-to-ordinary moment bridge described above.
function _incidence_moments_from(K, N::Integer)
    u1 = ones(Float64, N)
    μ, H = _gradient_and_hessian(K, u1)
    return (mean = μ, cov = Symmetric(H + Diagonal(μ)))
end

"""
    incidence_moments(offspring::MultiTypeOffspring, generation_time::Distribution,
        n::Integer; n_initial, reporting_probability = 1, reporting_delay = nothing,
        substeps = 1, seed_time = 0, tol = 1e-8, max_lag = 10_000)

Mean and covariance of the incidence counts of each type of a multi-type
branching process at steps `1:n`, started by `n_initial[j]` index cases of type
`j` at step 0. `generation_time` is shared by every type, and
`reporting_probability` and `reporting_delay` act as in the single-type
method, as do `substeps`, `seed_time`, `tol` and `max_lag`.

Returns a `(mean, cov)` named tuple: `mean[t, j]` is the expected count of
type `j` at step `t`, and `cov` is the covariance matrix of `vec(mean)`'s
entries, steps first and then types, so `cov[t + (j - 1) * n, t′ + (j′ - 1) * n]`
is the covariance between type `j` at step `t` and type `j′` at step `t′`.

# Examples

```julia
offspring = EpiBranch.MultiTypeOffspring([1.2 0.4; 0.3 0.9], R -> NegBin(R, 0.5))
m = incidence_moments(offspring, LogNormal(1.6, 0.5), 20; n_initial = [0, 1])
m.mean[end, :]  # expected count of each type on the last step
```
"""
function incidence_moments(
        offspring::MultiTypeOffspring, generation_time::Distribution, n::Integer;
        n_initial::AbstractVector{<:Real}, reporting_probability::Real = 1,
        reporting_delay = nothing, substeps::Integer = 1, seed_time::Union{Real, Distribution} = 0,
        tol::Real = 1.0e-8, max_lag::Int = 10_000
    )
    m = _n_types(offspring)
    n >= 1 || throw(ArgumentError("n must be ≥ 1"))
    substeps >= 1 || throw(ArgumentError("substeps must be ≥ 1"))
    length(n_initial) == m || throw(
        ArgumentError("n_initial needs one entry per type ($m), got $(length(n_initial))")
    )
    all(>=(0), n_initial) && sum(n_initial) > 0 ||
        throw(ArgumentError("n_initial must be ≥ 0 and not all zero"))
    0 < reporting_probability <= 1 ||
        throw(ArgumentError("reporting_probability must be in (0, 1]"))
    # `max_lag` counts steps, so the sub-step grid allows `substeps` times as many lags.
    w = _discretize_generation_interval(
        generation_time; tol, max_lag = max_lag * substeps, substeps
    )
    d = _discretize_report_delay(reporting_delay; tol, max_lag = max_lag * substeps, substeps)
    seed = _seed_pmfs(
        seed_time, generation_time, reporting_delay; tol, max_lag = max_lag * substeps, substeps
    )
    K(u) = _incidence_log_pgf(
        u, w, offspring, n, n_initial, reporting_probability, d, substeps; seed
    )
    μ, cov = _incidence_moments_from(K, n * m)
    return (mean = reshape(μ, n, m), cov = cov)
end
