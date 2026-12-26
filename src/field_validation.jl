# ── Intervention field validation ────────────────────────────────────

"""The information an intervention needs recorded on each person, such as
`:onset_time` for isolation, checked when the outbreak starts. Default: none."""
required_fields(::AbstractIntervention) = Symbol[]

"""Check that a person has all the information the interventions or
natural-history steps need (their [`required_fields`](@ref EpiBranch.required_fields)),
and raise an error naming the missing one and how to provide it."""
function _first_lacking_field(individual, items)
    for item in items, field in required_fields(item)
        haskey(individual.state, field) || return (item, field)
    end
    return nothing
end

function _throw_lacking_field(item, field)
    hint = _field_hint(field)
    return error("$(typeof(item)) requires field :$field on individuals. $hint")
end

function _validate_required_fields(individual, items)
    lacking = _first_lacking_field(individual, items)
    lacking === nothing || _throw_lacking_field(lacking...)
    return
end

function _field_hint(field::Symbol)
    hints = Dict(
        :onset_time => "Provide attributes = clinical_presentation(incubation_period = ...).",
        :asymptomatic => "Provide attributes = clinical_presentation(incubation_period = ...).",
        :incubation_period => "Provide attributes = clinical_presentation(incubation_period = ...).",
        :age => "Provide attributes = demographics(age_distribution = ...).",
        :sex => "Provide attributes = demographics(...)."
    )
    return get(
        hints, field,
        "Set this field via an attributes function, or add the step that " *
            "produces it to `progression`."
    )
end
