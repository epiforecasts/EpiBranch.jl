module EpiBranchForwardDiffExt

# `incidence_moments` gets the mean and covariance of the step counts from
# derivatives of a cumulant generating function. `ForwardDiff` supplies them
# here, so users who only simulate do not need it.

using EpiBranch: EpiBranch
using Distributions: Distributions, Gamma, scale, shape
using ForwardDiff: ForwardDiff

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

# `Gamma`'s cdf and quantile take no dual numbers. With a dual time, a dual
# probability or dual parameters, the cdf integrates the density over the
# unit interval, scaled by the time, so every dual level enters through the
# integrand and none is stripped and mixed back in at another level, which
# would confuse levels that share a tag, as `ForwardDiff.hessian`'s do. The
# value is that of the plain cdf, so a fit's log-likelihood is the same with
# or without derivatives.
const _DualGamma = Gamma{<:ForwardDiff.Dual}
EpiBranch._profile_cdf(profile::Gamma, τ::ForwardDiff.Dual) = _gamma_cdf(profile, τ)
EpiBranch._profile_cdf(profile::_DualGamma, τ::Real) = _gamma_cdf(profile, τ)
EpiBranch._profile_cdf(profile::_DualGamma, τ::ForwardDiff.Dual) = _gamma_cdf(profile, τ)

_plain_gamma(profile) = Gamma(EpiBranch._plain(shape(profile)), EpiBranch._plain(scale(profile)))

function _gamma_cdf(profile, τ)
    τ <= 0 && return zero(EpiBranch.pdf(profile, τ) * τ)
    integral = τ * EpiBranch._hazard_integral(u -> EpiBranch.pdf(profile, τ * u), 0.0, 1.0)
    exact = EpiBranch.cdf(_plain_gamma(profile), EpiBranch._plain(τ))
    return integral + (exact - EpiBranch._plain(integral))
end

# The quantile from the plain one, then Newton steps on the cdf in dual
# arithmetic: the plain value is already exact, and each step doubles the
# order up to which the derivatives are, so three steps give them to the
# seventh.
EpiBranch._profile_quantile(profile::Gamma, p::ForwardDiff.Dual) = _gamma_quantile(profile, p)
EpiBranch._profile_quantile(profile::_DualGamma, p::Real) = _gamma_quantile(profile, p)
EpiBranch._profile_quantile(profile::_DualGamma, p::ForwardDiff.Dual) = _gamma_quantile(profile, p)

function _gamma_quantile(profile, p)
    t = EpiBranch.quantile(_plain_gamma(profile), EpiBranch._plain(p))
    for _ in 1:3
        density = EpiBranch.pdf(profile, t)
        iszero(EpiBranch._plain(density)) && return t
        step = (p - _gamma_cdf(profile, t)) / density
        t += step - EpiBranch._plain(step)
    end
    return t
end

end
