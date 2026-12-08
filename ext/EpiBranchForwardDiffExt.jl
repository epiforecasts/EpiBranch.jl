module EpiBranchForwardDiffExt

# `incidence_moments` gets the mean and covariance of the step counts from
# derivatives of a cumulant generating function. `ForwardDiff` supplies them
# here, so users who only simulate do not need it.

using EpiBranch: EpiBranch
using Distributions: Beta, BetaPrime, Chisq, Erlang, FDist, Gamma, InverseGamma, params
using ForwardDiff: ForwardDiff
using QuadGK: quadgk

# Typed on `u` to specialise the untyped fallback in core. An untyped method
# would overwrite the fallback, and precompilation forbids that.
function EpiBranch._gradient_and_hessian(K, u::AbstractVector{<:Real})
    return ForwardDiff.gradient(K, u), ForwardDiff.hessian(K, u)
end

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
# such as `LogNormal` or a `MixtureModel`, keep their own cdf and quantile.
const _Incomplete = Union{Gamma, Erlang, InverseGamma, Chisq, Beta, BetaPrime, FDist}
const _DualIncomplete = Union{
    Gamma{<:ForwardDiff.Dual}, Erlang{<:ForwardDiff.Dual}, InverseGamma{<:ForwardDiff.Dual},
    Chisq{<:ForwardDiff.Dual}, Beta{<:ForwardDiff.Dual}, BetaPrime{<:ForwardDiff.Dual},
    FDist{<:ForwardDiff.Dual},
}
EpiBranch._profile_cdf(profile::_Incomplete, τ::ForwardDiff.Dual) = _incomplete_cdf(profile, τ)
EpiBranch._profile_cdf(profile::_DualIncomplete, τ::Real) = _incomplete_cdf(profile, τ)
EpiBranch._profile_cdf(profile::_DualIncomplete, τ::ForwardDiff.Dual) = _incomplete_cdf(profile, τ)

# Quadrature controls its error by this norm, which counts the derivatives
# at every level as well as the value; the default counts the value alone
# and stops before the derivatives in a shape parameter have converged.
_dual_norm(x::Real) = abs(x)
_dual_norm(x::ForwardDiff.Dual) = _dual_norm(ForwardDiff.value(x)) + sum(_dual_norm, ForwardDiff.partials(x); init = 0.0)

# Each of these families is built from its `params`.
function _plain_profile(profile)
    return Base.typename(typeof(profile)).wrapper(map(EpiBranch._plain, params(profile))...)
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

# The quantile from the plain one, then Newton steps on the cdf in dual
# arithmetic: the plain value is already exact, and each step doubles the
# order up to which the derivatives are, so three steps give them to the
# seventh.
EpiBranch._profile_quantile(profile::_Incomplete, p::ForwardDiff.Dual) = _incomplete_quantile(profile, p)
EpiBranch._profile_quantile(profile::_DualIncomplete, p::Real) = _incomplete_quantile(profile, p)
EpiBranch._profile_quantile(profile::_DualIncomplete, p::ForwardDiff.Dual) = _incomplete_quantile(profile, p)

function _incomplete_quantile(profile, p)
    t = EpiBranch.quantile(_plain_profile(profile), EpiBranch._plain(p))
    for _ in 1:3
        density = EpiBranch.pdf(profile, t)
        iszero(EpiBranch._plain(density)) && return t
        step = (p - _incomplete_cdf(profile, t)) / density
        t += step - EpiBranch._plain(step)
    end
    return t
end

end
