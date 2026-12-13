# A vaccine effect written outside the package, for the tests of the extension
# hooks. Each person draws a peak antibody titre at dosing from `peak`. The
# titre halves every `half_life` days, and one titre drives three effects, each
# through its own dose-response `titre / (titre + k)`: an exposure is blocked
# with probability set by `protective`, an onward transmission by `onward`
# (`Inf`, the default, gives none), and the states of `disease`, a `NamedTuple`
# of half-saturation constants, are reached with the probability its peak
# leaves. It defines the hooks of an `AbstractVaccineEffect` and, for the
# likelihood, the components of the hazard of a person.
struct _TitreEffect{D <: Distribution, S <: NamedTuple} <: AbstractVaccineEffect
    peak::D
    half_life::Float64
    protective::Float64
    onward::Float64
    disease::S
end

function _TitreEffect(peak, half_life, protective; onward = Inf, disease = (;))
    return _TitreEffect(peak, half_life, protective, Float64(onward), disease)
end

_response(titre, k) = titre / (titre + k)
_titre(e::_TitreEffect, peak, dt) = peak * 2.0^(-dt / e.half_life)
_titre_protection(e::_TitreEffect, peak, dt) = _response(_titre(e, peak, dt), e.protective)

EpiBranch.draw_protection(e::_TitreEffect, rng, ind) = rand(rng, e.peak)
EpiBranch.blocked_probability(e::_TitreEffect, peak, dt) = _titre_protection(e, peak, dt)
function EpiBranch.blocked_onward_probability(e::_TitreEffect, peak, dt)
    return isinf(e.onward) ? 0.0 : _response(_titre(e, peak, dt), e.onward)
end
EpiBranch.disease_protection(e::_TitreEffect, peak) = map(k -> _response(peak, k), e.disease)

# The titre of an infector is shared by everyone they could infect, which a
# likelihood over one susceptible at a time cannot sum over, so an effect with
# an onward response is simulated, not fitted.
function EpiBranch.infectiousness_scaling(e::_TitreEffect, host)
    isinf(e.onward) && return nothing
    throw(ArgumentError("a titre's effect on infectiousness is shared by every infectee"))
end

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
