"""
    Hospitalisation(; delay = …, rate = …, probability = 0.2, from = :onset_time)

Hospital admission: each case is admitted with probability `probability`
(default 0.2), `delay` days after symptom onset (or after `from`; unlike
[`Transition`](@ref), which counts from infection). Each case records
`:admitted` (`true`/`false`) and `:admission_time` (`Inf` if never admitted).
`delay`, `rate`, `probability` and `from` take the same forms as in
[`Reporting`](@ref); cases that never reached `from` are not admitted.

# Examples

```julia
# 20% admitted, a median of about 7 days after onset
Hospitalisation(delay = LogNormal(2.0, 0.5), probability = 0.2)
```

To admit only cases that meet some other condition (reported, traced,
vaccinated, ...), return `0.0` from a `probability` function when the
condition does not hold. Here only reported cases can be admitted; list
[`Reporting`](@ref) before `Hospitalisation` in the `progression` so reporting
is drawn first:

```julia
Hospitalisation(
    delay = LogNormal(2.0, 0.5),
    probability = (rng, ind) -> get(ind.state, :reported, false) ? 0.2 : 0.0
)
```

An admission drawn for a time after an outcome that ends the clinical course
([`ends_clinical_course`](@ref), `Death` by default) is reset to "not
admitted". A recovery leaves a later admission standing. To have admission
change the outcome instead of being dropped, give the terminal step `from = :admission_time`.
"""
struct Hospitalisation{D, P, F} <: AbstractClinicalTransition
    delay::D
    probability::P
    from::F
end

function Hospitalisation(;
        delay = nothing, rate = nothing, probability = 0.2, from = :onset_time
    )
    _check_probability(probability, "probability")
    return Hospitalisation(_transition_delay(delay, rate, "Hospitalisation"), probability, from)
end

required_fields(h::Hospitalisation) = _from_required(h.from)

function resolve_individual!(h::Hospitalisation, individual, state)
    anchor = _state_time(individual, h.from)
    time = transition_time(
        state.rng, individual, anchor, h.delay;
        probability = h.probability, purpose = :admitted
    )
    time === nothing && return nothing
    individual.state[:admitted] = true
    individual.state[:admission_time] = time
    return nothing
end
