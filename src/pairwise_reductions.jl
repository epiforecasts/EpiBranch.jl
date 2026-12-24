# ── Row-grouped reductions ───────────────────────────────────────────
#
# `pairwise_surv_loglik` and `pairwise_surv_loglik_by_component` evaluate the
# same two passes over `layout`'s rows and differ only in which rows add into
# a shared number and which add into their own. A `PairwiseReduction` says
# that, so the maths underneath is written once.

"""
    PairwiseReduction

How the pairwise likelihood is split into groups, for example by household,
age stratum or spatial patch, so that each group's log-likelihood is reported
separately. A subtype defines [`ngroups`](@ref EpiBranch.ngroups) (how many
groups) and [`group`](@ref EpiBranch.group) (which group a person's terms add
into), and nothing else. [`pairwise_surv_loglik`](@ref) puts everything into
one group; [`pairwise_surv_loglik_by_component`](@ref) groups by household or
connected part of the network. A new grouping is written the same way from
outside the package and evaluated with [`pairwise_reduce`](@ref
EpiBranch.pairwise_reduce).
"""
abstract type PairwiseReduction end

"""
    ngroups(reduction::PairwiseReduction) -> Int

How many groups `reduction` splits the pairwise likelihood into. A
[`PairwiseReduction`](@ref) subtype defines this.
"""
function ngroups(reduction::PairwiseReduction)
    throw(
        ArgumentError(
            "$(nameof(typeof(reduction))) needs a method for " *
                "`EpiBranch.ngroups` giving how many groups it sums rows into"
        )
    )
end

"""
    group(reduction::PairwiseReduction, host::Int) -> Int

Which of `reduction`'s `1:ngroups(reduction)` groups the likelihood terms of
person `host` add into. A [`PairwiseReduction`](@ref) subtype defines this.
"""
function group(reduction::PairwiseReduction, host)
    throw(
        ArgumentError(
            "$(nameof(typeof(reduction))) needs a method for " *
                "`EpiBranch.group` naming which group a host's rows add into"
        )
    )
end

# `pairwise_surv_loglik`'s grouping: every row shares the one group its
# scalar result is returned as.
struct _TotalLogLik <: PairwiseReduction end
ngroups(::_TotalLogLik) = 1
group(::_TotalLogLik, host) = 1

# `pairwise_surv_loglik_by_component`'s grouping: a row's group is its
# susceptible's connected component (shared with its infector, because the
# contact structure is what makes them a possible pair), read off the layout
# it was compiled from.
struct _ByComponent <: PairwiseReduction
    component::Vector{Int}
    ncomponents::Int
end
ngroups(r::_ByComponent) = r.ncomponents
group(r::_ByComponent, host) = r.component[host]

# The running state of a reduction: one number per group, and which groups
# are already known impossible; their rows are then skipped and their number
# stays -Inf regardless of what else would be added. A group's number widens
# if a row adds a wider type than it currently holds: a covariate kernel may
# hold its fitted parameters on only some rows, and the type probe behind the
# initial `T` can miss them. A vector element cannot widen as a bare local
# does, so `_add!` below checks and widens explicitly.
struct _GroupTotals{T}
    ll::Vector{T}
    infeasible::Vector{Bool}
end
function _GroupTotals(reduction::PairwiseReduction, ::Type{T}) where {T}
    n = ngroups(reduction)
    return _GroupTotals{T}([zero(T) for _ in 1:n], falses(n))
end

function _add!(reduction::PairwiseReduction, totals::_GroupTotals{T}, host, Δ) where {T}
    g = group(reduction, host)
    totals.infeasible[g] && return totals
    S = promote_type(T, typeof(Δ))
    widened = S === T ? totals : _GroupTotals{S}(convert(Vector{S}, totals.ll), totals.infeasible)
    widened.ll[g] += Δ
    return widened
end

function _infeasible!(reduction::PairwiseReduction, totals::_GroupTotals{T}, host) where {T}
    g = group(reduction, host)
    totals.ll[g] = T(-Inf)
    totals.infeasible[g] = true
    return totals
end

_is_infeasible(reduction::PairwiseReduction, totals::_GroupTotals, host) =
    totals.infeasible[group(reduction, host)]

# A reduction's result is its vector of group totals, bar `_TotalLogLik`'s
# single group, which is returned as the bare scalar `pairwise_surv_loglik`
# promises.
_result(::PairwiseReduction, totals::_GroupTotals) = totals.ll
_result(::_TotalLogLik, totals::_GroupTotals) = totals.ll[1]

"""
    pairwise_reduce(reduction::PairwiseReduction, kernel, data::InfectionLayer,
                     layout::ContactPairsLayout; external_hazard = 0.0,
                     susceptibility = nothing) -> Vector{<:Real}

The pairwise log-likelihood split into the groups of `reduction`, a
[`PairwiseReduction`](@ref): returns one log-likelihood per group,
`ngroups(reduction)` in all. [`pairwise_surv_loglik`](@ref) and
[`pairwise_surv_loglik_by_component`](@ref) are this call with their own
groupings; a new grouping (by stratum, by spatial patch) calls it directly with
its own `PairwiseReduction` subtype. The other arguments are as in
`pairwise_surv_loglik`.
"""
function pairwise_reduce(
        reduction::PairwiseReduction, kernel, data::InfectionLayer,
        layout::ContactPairsLayout; external_hazard = 0.0, susceptibility = nothing
    )
    extsrc, tfollow, T = _pairwise_setup(kernel, data, layout, external_hazard)
    mixtures = _host_mixtures(susceptibility, data, layout.sus_unique)
    scalings = _infector_scalings(susceptibility, data, layout, eachindex(layout.sus_unique))
    scalings === nothing || _refuse_mass_action(external_hazard, "an infectiousness scaling")
    # A per-edge or covariate kernel's parameter type is only known at run time;
    # the function barrier keeps the passes type-stable.
    return _pairwise_surv_loglik(
        kernel, extsrc, data, layout, tfollow, reduction,
        promote_type(T, _mixtures_partype(mixtures), _scalings_partype(scalings)),
        mixtures, scalings
    )
end

function _pairwise_surv_loglik(
        kernel, extsrc, data, layout, tfollow,
        reduction::PairwiseReduction, ::Type{T}, mixtures = nothing, scalings = nothing
    ) where {T}
    totals = _GroupTotals(reduction, T)
    # An infected host that is not conditioned on and has no possible infector
    # cannot have been infected, unless that infection falls after the end of
    # follow-up; mark its group before any pass runs.
    @inbounds for j in layout.no_rows
        tj = data.infection_time[j]
        (isnan(tj) || tj > tfollow) || (totals = _infeasible!(reduction, totals, j))
    end
    if !all(totals.infeasible)
        gaps = _removal_gaps(data)
        totals = _pairwise_susceptibles(
            reduction, kernel, extsrc, data, layout, tfollow, totals, mixtures, gaps,
            eachindex(layout.sus_unique), scalings
        )
    end
    return _result(reduction, totals)
end

# One pass over the susceptibles, each evaluated by `_component_loglik` (or
# `_mixture_loglik` where an effect modifies it) and added into its group. A
# susceptible is exposed to its possible infectors until it is infected, and to
# the community hazard until the earlier of that and `community_end`, after which
# there are no more introductions. Nothing is at risk after the end of
# follow-up, and a host infected after it has escaped until then as far as the
# data show. Every host in the layout is explained: an infected one with no
# positive hazard at its infection time has density zero, and its group is
# impossible: mark it rather than adding it, so that the derivative is zero
# too. Adding it would leave the derivatives of the other hosts' finite terms
# sitting alongside an infinite value, whereas the log-density is -Inf
# throughout a neighbourhood of the parameters, because impossibility is a
# discrete fact of the fixed times.
function _pairwise_susceptibles(
        reduction, kernel, extsrc, data, layout, tfollow, totals, mixtures = nothing,
        gaps = nothing, positions = eachindex(layout.sus_unique), scalings = nothing
    )
    @inbounds for g in positions
        j = layout.sus_unique[g]
        _is_infeasible(reduction, totals, j) && continue
        T = eltype(totals.ll)
        tj = data.infection_time[j]
        mixture = mixtures === nothing ? nothing : get(mixtures, j, nothing)
        v = if mixture === nothing
            _component_loglik(
                nothing, kernel, extsrc, data, layout, layout.sus_row_ranges[g], tj,
                tfollow, T, gaps, scalings
            )
        else
            _mixture_loglik(mixture, kernel, extsrc, data, layout, g, tfollow, T, gaps, scalings)
        end
        totals = _is_minus_inf(v) === true ? _infeasible!(reduction, totals, j) : _add!(reduction, totals, j, v)
    end
    return totals
end

# ── Per-component contributions ──────────────────────────────────────
#
# A sampler that updates the latent infection layer one connected component at
# a time (a household, say) accepts or rejects the move on that component's
# own share of the log-likelihood. Every row's susceptible and infector share a
# component, because the contact structure is what makes them a possible pair, so
# the total is exactly the sum of the per-component contributions below.

"""
    pairwise_surv_loglik_by_component(kernel, data::InfectionLayer, layout::ContactPairsLayout;
                                      external_hazard = 0.0,
                                      susceptibility = nothing) -> Vector{<:Real}
    pairwise_surv_loglik_by_component(kernel, data::InfectionLayer;
                                      external_hazard = 0.0,
                                      susceptibility = nothing) -> Vector{<:Real}

[`pairwise_surv_loglik`](@ref) split by household (or by connected part of a
contact network): entry `c` is the log-likelihood of group `c` of `layout`,
and `sum(pairwise_surv_loglik_by_component(...)) == pairwise_surv_loglik(...)`.
`layout.component` gives each person's group and `layout.ncomponents` their
number.

A group containing an infected person whom no possible infector can explain
gets `-Inf`, as does the total, but the other groups keep their finite values.
A sampler that imputes infection times one household at a time can therefore
accept or reject each proposal on its own entry without rebuilding the layout.

The arguments are as in [`pairwise_surv_loglik`](@ref); see also
[`PairwiseReduction`](@ref) for other groupings.
"""
function pairwise_surv_loglik_by_component(
        kernel, data::InfectionLayer, layout::ContactPairsLayout;
        external_hazard = 0.0, susceptibility = nothing
    )
    reduction = _ByComponent(layout.component, layout.ncomponents)
    return pairwise_reduce(
        reduction, kernel, data, layout; external_hazard, susceptibility
    )
end

function pairwise_surv_loglik_by_component(
        kernel, data::InfectionLayer; external_hazard = 0.0,
        susceptibility = nothing
    )
    layout = compile_contact_pairs(data; external_hazard)
    return pairwise_surv_loglik_by_component(kernel, data, layout; external_hazard, susceptibility)
end

# ── Local evaluation ─────────────────────────────────────────────────

"""
    pairwise_affected_hosts(layout::ContactPairsLayout, j::Integer) -> Vector{Int}

Person `j` and every susceptible `j` could have infected: the people whose
terms change when `j`'s times change.
"""
function pairwise_affected_hosts(layout::ContactPairsLayout, j::Integer)
    1 <= j <= layout.nhosts ||
        throw(ArgumentError("host $j is outside the $(layout.nhosts) hosts of the layout"))
    rows = view(layout.infector_rows, layout.infector_ptr[j]:(layout.infector_ptr[j + 1] - 1))
    return unique!(vcat(Int(j), layout.sus[rows]))
end

_population_hazard(::Any) = false
_population_hazard(::MassActionHazard) = true
_population_hazard(s::SumHazard) = any(_population_hazard, s.sources)

"""
    pairwise_surv_loglik_hosts(kernel, data::InfectionLayer, layout::ContactPairsLayout,
                               hosts; external_hazard = 0.0,
                               susceptibility = nothing) -> Real

The part of [`pairwise_surv_loglik`](@ref) contributed by `hosts`. The result
is `-Inf` if any of `hosts` is infected and nothing can explain it. When
person `j`'s times change, the change in log-likelihood is the sum over
[`pairwise_affected_hosts`](@ref)`(layout, j)` after the change minus before:

```julia
hosts = pairwise_affected_hosts(layout, j)
before = pairwise_surv_loglik_hosts(kernel, data, layout, hosts)
data.infection_time[j] = proposal   # with the infectious and removal times that move with it
after = pairwise_surv_loglik_hosts(kernel, data, layout, hosts)
```

The arguments are as in [`pairwise_surv_loglik`](@ref), except that a
[`MassActionHazard`](@ref) is refused.
"""
function pairwise_surv_loglik_hosts(
        kernel, data::InfectionLayer, layout::ContactPairsLayout, hosts;
        external_hazard = 0.0, susceptibility = nothing
    )
    _population_hazard(external_hazard) && throw(
        ArgumentError(
            "a mass-action external_hazard depends on every infectious window, so " *
                "its terms cannot be evaluated for some hosts alone; use pairwise_surv_loglik"
        )
    )
    hosts = unique(hosts)
    all(j -> 1 <= j <= layout.nhosts, hosts) ||
        throw(ArgumentError("hosts must lie in 1:$(layout.nhosts)"))
    extsrc, tfollow, T = _pairwise_setup(kernel, data, layout, external_hazard, hosts)
    mixtures = _host_mixtures(susceptibility, data, hosts)
    positions = [layout.sus_position[j] for j in hosts if layout.sus_position[j] > 0]
    scalings = _infector_scalings(susceptibility, data, layout, positions)
    T = promote_type(T, _mixtures_partype(mixtures), _scalings_partype(scalings))
    return _pairwise_surv_loglik_hosts(
        kernel, extsrc, data, layout, tfollow, hosts, T, mixtures, scalings
    )
end

"""
    pairwise_surv_loglik_change(kernel, data::InfectionLayer, layout::ContactPairsLayout,
                                j::Integer, time::Real; condition_on = RecruitedIndex(),
                                external_hazard = 0.0, susceptibility = nothing) -> Real

The change in [`pairwise_surv_loglik`](@ref) when person `j`'s infection time
moves to `time`. `j`'s infectious and removal times shift by the same amount;
times in `data.host_times` stay. `data` is left as it was. The result is `-Inf`
when the move makes the data impossible and `Inf` when it makes impossible data
possible.

`layout` is the one built for `data` before the move, with the same
`condition_on` and `external_hazard`. If the move changes which person in `j`'s
group a rule such as [`EarliestInfected`](@ref) conditions on, rebuild `layout`
with [`compile_contact_pairs`](@ref) once the move is accepted. The other
arguments are as in [`pairwise_surv_loglik_hosts`](@ref).
"""
function pairwise_surv_loglik_change(
        kernel, data::InfectionLayer, layout::ContactPairsLayout, j::Integer, time::Real;
        condition_on::ConditionOn = RecruitedIndex(), external_hazard = 0.0,
        susceptibility = nothing
    )
    1 <= j <= layout.nhosts ||
        throw(ArgumentError("host $j is outside the $(layout.nhosts) hosts of the layout"))
    old = data.infection_time[j]
    (isnan(old) || !isfinite(time)) && throw(
        ArgumentError("person $j needs an infection time and a finite new time")
    )
    original = (old, data.infectious_time[j], data.removal_time[j])
    δ = time - old
    shifted = (time, original[2] + δ, original[3] + δ)
    function set!(times)
        data.infection_time[j], data.infectious_time[j], data.removal_time[j] = times
        return nothing
    end
    evaluate(lay, hosts) = pairwise_surv_loglik_hosts(
        kernel, data, lay, hosts; external_hazard, susceptibility
    )
    local before, after
    try
        members = condition_on isa RecruitedIndex ? Int[] :
            findall(==(layout.component[j]), layout.component)
        conditioned_after = _conditioned_members(condition_on, data, members, shifted, set!)
        set!(original)
        moved = !isempty(members) &&
            _conditioned_members(condition_on, data, members, original, set!) != conditioned_after
        before = evaluate(layout, moved ? members : pairwise_affected_hosts(layout, j))
        set!(shifted)
        after = if moved
            evaluate(compile_contact_pairs(data; external_hazard, condition_on), members)
        else
            evaluate(layout, pairwise_affected_hosts(layout, j))
        end
    finally
        set!(original)
    end
    return after == -Inf ? oftype(after - before, -Inf) : after - before
end

# The members of a group that `rule` conditions on, with `j`'s times set to `times`.
function _conditioned_members(rule::ConditionOn, data, members, times, set!)
    set!(times)
    return members[condition_mask(rule, data)[members]]
end

function _conditioned_members(::EarliestInfected, data, members, times, set!)
    set!(times)
    best, host = Inf, 0
    for i in members
        t = data.infection_time[i]
        if !isnan(t) && (host == 0 || t < best)
            best, host = t, i
        end
    end
    return [host]
end

function _pairwise_surv_loglik_hosts(
        kernel, extsrc, data, layout, tfollow, hosts, ::Type{T}, mixtures, scalings = nothing
    ) where {T}
    reduction = _TotalLogLik()
    totals = _GroupTotals(reduction, T)
    positions = Int[]
    for j in hosts
        g = layout.sus_position[j]
        if g > 0
            push!(positions, g)
        elseif insorted(j, layout.no_rows)
            tj = data.infection_time[j]
            (isnan(tj) || tj > tfollow) || return T(-Inf)
        end
    end
    totals = _pairwise_susceptibles(
        reduction, kernel, extsrc, data, layout, tfollow, totals, mixtures,
        _removal_gaps(data), positions, scalings
    )
    return _result(reduction, totals)
end
