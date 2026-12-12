# A vaccine effect written outside the package, for the tests of the extension
# hooks. A share `protected` of people is fully protected from day 14 of the
# dose; the rest have a leaky protection `leaky` from day 7. It defines the two
# hooks of an `AbstractVaccineEffect`, the delay to the first part, and, for
# the likelihood, the components of a person's hazard.
struct _StagedEffect <: AbstractVaccineEffect
    protected::Float64
    leaky::Float64
end

EpiBranch.draw_protection(e::_StagedEffect, rng, ind) = rand(rng) < e.protected
function EpiBranch.blocked_probability(e::_StagedEffect, protected, dt)
    protected && return dt >= 14.0 ? 1.0 : 0.0
    return dt >= 7.0 ? e.leaky : 0.0
end
EpiBranch.immunity_delay(::_StagedEffect, protected) = 7.0

# The immunity time recorded for the dose is the day the leaky part starts.
function EpiBranch.susceptibility_components(e::_StagedEffect, host)
    τ = get(host.state, :immunity_time, Inf)
    isfinite(τ) || return nothing
    return (
        e.protected => EpiBranch.HazardScaling(τ + 7.0, 0.0),
        (1 - e.protected) => EpiBranch.HazardScaling(τ, 1 - e.leaky),
    )
end
