module EpiBranchForwardDiffExt

# `incidence_moments` gets the mean and covariance of the step counts from
# derivatives of a cumulant generating function. `ForwardDiff` supplies them
# here, so users who only simulate do not need it.

using EpiBranch: EpiBranch
using Distributions: Distributions, AffineDistribution, Beta, BetaPrime, Chi, Chisq, Erlang, FDist, Gamma,
    InverseGamma, MixtureModel, components, params, partype, probs
using ForwardDiff: ForwardDiff
using QuadGK: quadgk

# Typed on `u` to specialise the untyped fallback in core. An untyped method
# would overwrite the fallback, and precompilation forbids that.
function EpiBranch._gradient_and_hessian(K, u::AbstractVector{<:Real})
    return ForwardDiff.gradient(K, u), ForwardDiff.hessian(K, u)
end

EpiBranch._loglik_gradient(f, θ::AbstractVector{<:Real}) = ForwardDiff.gradient(f, θ)

# A value stripped of every dual level, for the ends of a bracket.
EpiBranch._plain(x::ForwardDiff.Dual) = EpiBranch._plain(ForwardDiff.value(x))

# A fixed point has converged only once its derivatives have as well.
function EpiBranch._fixed_point_gap(a::ForwardDiff.Dual, b::ForwardDiff.Dual)
    gap = EpiBranch._fixed_point_gap(ForwardDiff.value(a), ForwardDiff.value(b))
    for (pa, pb) in zip(ForwardDiff.partials(a), ForwardDiff.partials(b))
        gap = max(gap, EpiBranch._fixed_point_gap(pa, pb))
    end
    return gap
end

# The cdf of a profile in a dual time, for profiles whose cdf takes no dual
# numbers: its value at the plain time plus the density times the dual part
# of the time. Written as arithmetic on duals, it keeps derivatives at every
# nesting level.
function EpiBranch._profile_cdf(profile, τ::ForwardDiff.Dual)
    x = ForwardDiff.value(τ)
    return EpiBranch._profile_cdf(profile, x) + EpiBranch.pdf(profile, x) * (τ - x)
end

# The families whose cdf and quantile go through the incomplete gamma or beta
# functions, which take no dual numbers. With a dual time, a dual probability
# or dual parameters, the cdf integrates the density, which does take them,
# over the unit interval scaled by the time, so every dual level enters
# through the integrand and none is stripped and mixed back in at another
# level, which would confuse levels that share a tag, as
# `ForwardDiff.hessian`'s do. The value is that of the plain cdf, so a fit's
# log-likelihood is the same with or without derivatives. Other profiles,
# such as `LogNormal` or `Weibull`, keep their own cdf and quantile.
const _Incomplete = Union{Gamma, Erlang, InverseGamma, Chi, Chisq, Beta, BetaPrime, FDist}
const _DualIncomplete = Union{
    Gamma{<:ForwardDiff.Dual}, Erlang{<:ForwardDiff.Dual}, InverseGamma{<:ForwardDiff.Dual},
    Chi{<:ForwardDiff.Dual}, Chisq{<:ForwardDiff.Dual}, Beta{<:ForwardDiff.Dual}, BetaPrime{<:ForwardDiff.Dual},
    FDist{<:ForwardDiff.Dual},
}
EpiBranch._profile_cdf(profile::_Incomplete, τ::ForwardDiff.Dual) = _incomplete_cdf(profile, τ)
EpiBranch._profile_cdf(profile::_DualIncomplete, τ::Real) = _incomplete_cdf(profile, τ)
EpiBranch._profile_cdf(profile::_DualIncomplete, τ::ForwardDiff.Dual) = _incomplete_cdf(profile, τ)

# A shifted or scaled profile and a mixture take their cdf from their parts,
# so a part from one of the families above gets its derivatives there.
function _affine_cdf(d::AffineDistribution, τ)
    F = EpiBranch._profile_cdf(d.ρ, (τ - d.μ) / d.σ)
    return d.σ > 0 ? F : 1 - F
end
EpiBranch._profile_cdf(d::AffineDistribution, τ::Real) = _affine_cdf(d, τ)
EpiBranch._profile_cdf(d::AffineDistribution, τ::ForwardDiff.Dual) = _affine_cdf(d, τ)

function _mixture_cdf(d::MixtureModel, τ)
    return sum(w * EpiBranch._profile_cdf(c, τ) for (c, w) in zip(components(d), probs(d)))
end
EpiBranch._profile_cdf(d::MixtureModel, τ::Real) = _mixture_cdf(d, τ)
EpiBranch._profile_cdf(d::MixtureModel, τ::ForwardDiff.Dual) = _mixture_cdf(d, τ)

# Quadrature controls its error by this norm, which counts the derivatives
# at every level as well as the value; the default counts the value alone
# and stops before the derivatives in a shape parameter have converged.
_dual_norm(x::Real) = abs(x)
_dual_norm(x::ForwardDiff.Dual) = _dual_norm(ForwardDiff.value(x)) + sum(_dual_norm, ForwardDiff.partials(x); init = 0.0)

# Each of these families is built from its `params`; a shift or a mixture
# from its parts.
function _plain_profile(profile)
    return Base.typename(typeof(profile)).wrapper(map(EpiBranch._plain, params(profile))...)
end
function _plain_profile(d::AffineDistribution)
    return AffineDistribution(EpiBranch._plain(d.μ), EpiBranch._plain(d.σ), _plain_profile(d.ρ))
end
function _plain_profile(d::MixtureModel)
    return MixtureModel(map(_plain_profile, components(d)), map(EpiBranch._plain, probs(d)))
end

function _incomplete_cdf(profile, τ)
    τ <= 0 && return zero(EpiBranch.pdf(profile, τ) * τ)
    # a bounded support ends the integral; the cdf is one from there on
    top = maximum(profile)
    τ >= top && return one(EpiBranch.pdf(profile, τ) * τ)
    integral = τ * first(quadgk(u -> EpiBranch.pdf(profile, τ * u), 0.0, 1.0; norm = _dual_norm))
    exact = EpiBranch.cdf(_plain_profile(profile), EpiBranch._plain(τ))
    return integral + (exact - EpiBranch._plain(integral))
end

# Ratio of the survival function to its plain value: the integral of the
# density above `τ`, divided by that value. The derivatives come from the upper
# tail directly. Taking them from one minus the cdf would pass the quadrature
# error of the cdf on to a small survival function. The scaling keeps the
# integrand finite where the survival function underflows. The value is one.
function _tail_ratio(profile, τ, plain)
    top = maximum(profile)
    (τ <= 0 || τ >= top) && return one(EpiBranch.pdf(profile, τ) * τ)
    if isfinite(top)
        w = top - τ
        integral = w * first(
            quadgk(
                u -> exp(EpiBranch.logpdf(profile, τ + w * u) - plain), 0.0, 1.0; norm = _dual_norm
            )
        )
    else
        integral = first(
            quadgk(
                s -> exp(EpiBranch.logpdf(profile, τ + s) - plain), 0.0, Inf; norm = _dual_norm
            )
        )
    end
    return one(integral) + (integral - EpiBranch._plain(integral))
end

# Values are the plain ones; only the derivatives come from `_tail_ratio`.
function _incomplete_ccdf(profile, τ)
    S = EpiBranch.ccdf(_plain_profile(profile), EpiBranch._plain(τ))
    S == 0 && return _tail_ratio(profile, τ, 0.0) * S
    return S * _tail_ratio(profile, τ, log(S))
end

function _incomplete_logccdf(profile, τ)
    plain = EpiBranch.logccdf(_plain_profile(profile), EpiBranch._plain(τ))
    R = _tail_ratio(profile, τ, plain)
    plain == -Inf && return convert(typeof(R), -Inf)
    return plain + log(R)
end

function _incomplete_logcdf(profile, τ)
    c = _incomplete_cdf(profile, τ)
    plain = EpiBranch.logcdf(_plain_profile(profile), EpiBranch._plain(τ))
    plain == -Inf && return convert(typeof(c), -Inf)
    return plain + (log(c) - EpiBranch._plain(log(c)))
end

# One method per family. Distributions defines these on each family, so a
# method on their union would be ambiguous with them. Each method here names
# the dual parameter types, which makes it more specific than a method on
# `Gamma{<:Dual}` or `Dual` alone. EpiAwareADTools defines `logcdf` and
# `logccdf` on those for `Gamma` and `Beta`. A method with the same signature
# would overwrite theirs or be overwritten, depending on load order.
for T in (Gamma, Erlang, InverseGamma, Chi, Chisq, Beta, BetaPrime, FDist),
        (f, g) in (
            (:cdf, :_incomplete_cdf), (:ccdf, :_incomplete_ccdf),
            (:logcdf, :_incomplete_logcdf), (:logccdf, :_incomplete_logccdf),
        )

    @eval begin
        function Distributions.$f(d::$T, τ::ForwardDiff.Dual{G, V, N}) where {G, V, N}
            return $g(d, τ)
        end
        function Distributions.$f(d::$T{ForwardDiff.Dual{G, V, N}}, τ::Real) where {G, V, N}
            return $g(d, τ)
        end
        function Distributions.$f(
                d::$T{ForwardDiff.Dual{G, V, N}}, τ::ForwardDiff.Dual{H, W, M}
            ) where {G, V, N, H, W, M}
            return $g(d, τ)
        end
    end
end

# The quantile from the plain one, then Newton steps on the cdf in dual
# arithmetic: the plain value is already exact, and each step doubles the
# order up to which the derivatives are, so three steps give them to the
# seventh.
EpiBranch._profile_quantile(profile::_Incomplete, p::ForwardDiff.Dual) = _incomplete_quantile(profile, p)
EpiBranch._profile_quantile(profile::_DualIncomplete, p::Real) = _incomplete_quantile(profile, p)
EpiBranch._profile_quantile(profile::_DualIncomplete, p::ForwardDiff.Dual) = _incomplete_quantile(profile, p)

function _affine_quantile(d::AffineDistribution, p)
    return d.μ + d.σ * EpiBranch._profile_quantile(d.ρ, d.σ > 0 ? p : 1 - p)
end
EpiBranch._profile_quantile(d::AffineDistribution, p::Real) = _affine_quantile(d, p)
EpiBranch._profile_quantile(d::AffineDistribution, p::ForwardDiff.Dual) = _affine_quantile(d, p)

# A mixture's own quantile searches on its cdf, which fails with dual
# parameters in a part from the families above.
function EpiBranch._profile_quantile(d::MixtureModel, p::Real)
    return partype(d) <: ForwardDiff.Dual ? _incomplete_quantile(d, p) : EpiBranch.quantile(d, p)
end
EpiBranch._profile_quantile(d::MixtureModel, p::ForwardDiff.Dual) = _incomplete_quantile(d, p)

function _incomplete_quantile(profile, p)
    t = EpiBranch.quantile(_plain_profile(profile), EpiBranch._plain(p))
    for _ in 1:3
        density = EpiBranch.pdf(profile, t)
        iszero(EpiBranch._plain(density)) && return t
        step = (p - EpiBranch._profile_cdf(profile, t)) / density
        t += step - EpiBranch._plain(step)
    end
    return t
end

end
