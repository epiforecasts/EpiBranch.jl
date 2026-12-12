# A vaccine effect written outside the package, for the tests of the extension
# hooks. Each person draws a peak antibody titre at dosing from `peak`. The
# titre halves every `half_life` days, and an exposure is blocked with
# probability `titre / (titre + protective)`. It defines the two hooks of an
# `AbstractVaccineEffect` and, for the likelihood, the components of the
# hazard of a person.
struct _TitreEffect{D <: Distribution} <: AbstractVaccineEffect
    peak::D
    half_life::Float64
    protective::Float64
end

_titre_protection(e::_TitreEffect, peak, dt) = (t = peak * 2.0^(-dt / e.half_life); t / (t + e.protective))

EpiBranch.draw_protection(e::_TitreEffect, rng, ind) = rand(rng, e.peak)
EpiBranch.blocked_probability(e::_TitreEffect, peak, dt) = _titre_protection(e, peak, dt)

# The peaks are a grid of midpoint quantiles of the law, each a component of
# equal weight.
function EpiBranch.susceptibility_components(e::_TitreEffect, host; n = 100)
    τ = get(host.state, :immunity_time, Inf)
    isfinite(τ) || return nothing
    return ntuple(n) do i
        peak = quantile(e.peak, (i - 0.5) / n)
        (1 / n) => EpiBranch.HazardScaling(τ, dt -> 1 - _titre_protection(e, peak, dt))
    end
end
