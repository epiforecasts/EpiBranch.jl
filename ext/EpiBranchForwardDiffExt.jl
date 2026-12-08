module EpiBranchForwardDiffExt

# `incidence_moments` gets the mean and covariance of the step counts from
# derivatives of a cumulant generating function. `ForwardDiff` supplies them
# here, so users who only simulate do not need it.

using EpiBranch: EpiBranch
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

# The cdf of a profile in a dual time, for profiles such as `Gamma` whose cdf
# takes no dual numbers: its value at the plain time plus the density times
# the dual part of the time. Written as arithmetic on duals, it keeps
# derivatives at every nesting level and in profile parameters of any tag.
function EpiBranch._profile_cdf(profile, τ::ForwardDiff.Dual)
    x = ForwardDiff.value(τ)
    return EpiBranch._profile_cdf(profile, x) + EpiBranch.pdf(profile, x) * (τ - x)
end

# The cdf of a profile with dual parameters at a plain time, for the same
# profiles: the derivatives come from integrating the density, which takes
# dual parameters, and the value from the cdf of the plain profile, so a
# fit's log-likelihood is the same with or without derivatives.
function EpiBranch._profile_cdf(::Type{<:ForwardDiff.Dual}, profile, τ::Real)
    lo = EpiBranch._plain(max(zero(τ), minimum(profile)))
    τ <= lo && return zero(EpiBranch.pdf(profile, τ))
    integral = EpiBranch._hazard_integral(t -> EpiBranch.pdf(profile, t), lo, τ)
    exact = EpiBranch.cdf(EpiBranch._plain_profile(profile), τ)
    return integral + (exact - EpiBranch._plain(integral))
end

function EpiBranch._plain_profile(::Type{<:ForwardDiff.Dual}, profile)
    plain = map(EpiBranch._plain, EpiBranch.params(profile))
    return Base.typename(typeof(profile)).wrapper(plain...)
end

end
