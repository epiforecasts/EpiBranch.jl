# Key for protection recorded through `prevent_symptoms!`, kept apart from the
# per-dose vaccine entries so that withdrawing a dose does not drop it.
const _SYMPTOM_PREVENTED_KEY = :symptom_prevented_from

"""
    symptoms_prevented_time(ind)

Day from which protection against symptoms applies to the person, in days
since the start of the outbreak (`Inf` if nothing protects them): the earliest
of the protection recorded by [`prevent_symptoms!`](@ref
EpiBranch.prevent_symptoms!) and that of any vaccine dose whose
`symptomatic` draw succeeded. Whether it keeps a given case from
developing symptoms depends on when the case would have had onset; see
[`is_asymptomatic`](@ref).
"""
function symptoms_prevented_time(ind::Individual{T}) where {T}
    return _state_real(ind.state, :symptom_protection_from, T(Inf))
end

"""
    prevent_symptoms!(ind, from)

Record that something protects the person against symptoms from day `from`:
a case whose symptom onset would come at or after `from` never develops
symptoms (it counts as [`is_asymptomatic`](@ref) and has no
[`onset_time`](@ref)), as with a vaccine dose with a `symptomatic` disease efficacy. For
intervention authors, such as an antiviral that prevents symptoms: call it
from an intervention hook for any person, whether or not they are infected
yet. If it is called more than once, the earliest `from` counts. Unlike
[`abort_infection!`](@ref EpiBranch.abort_infection!), the infection carries
on, so the person stays infectious.
"""
function prevent_symptoms!(ind::Individual{T}, from::Real) where {T}
    ind.state[_SYMPTOM_PREVENTED_KEY] = min(
        _state_real(ind.state, _SYMPTOM_PREVENTED_KEY, T(Inf)), T(from)
    )
    _refresh_symptom_protection!(ind)
    return nothing
end

# Rebuild the combined entry read by `symptoms_prevented_time` from the
# per-dose entries and the `prevent_symptoms!` entry, and the onset that
# depends on it. Kept as one entry to avoid scanning the state when reading
# symptom status. Called when protection is recorded or withdrawn.
function _refresh_symptom_protection!(ind::Individual{T}) where {T}
    earliest = _state_real(ind.state, _SYMPTOM_PREVENTED_KEY, T(Inf))
    for (key, value) in ind.state
        value isa Real || continue
        startswith(String(key), "symptom_protection_time") || continue
        earliest = min(earliest, T(value))
    end
    if isfinite(earliest)
        ind.state[:symptom_protection_from] = earliest
    else
        delete!(ind.state, :symptom_protection_from)
    end
    _set_onset_from_incubation!(ind)
    return nothing
end

# Whether a vaccine dose keeps this case from developing symptoms: its
# protection has begun by the time the case would have had onset.
function _symptoms_prevented(ind::Individual)
    haskey(ind.state, :symptom_protection_from) || return false
    inc = _state_real(ind.state, :incubation_period, NaN)
    return symptoms_prevented_time(ind) <= ind.infection_time + inc
end
