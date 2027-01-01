# ── Compiled pair layout ─────────────────────────────────────────────
#
# In inference the contact structure, the index cases and the set of
# ever-infected hosts are fixed across gradient evaluations; only the augmented
# infection and infectious times move. `ContactPairsLayout` holds everything
# that does not depend on those times: row → (susceptible, infector, the edge it
# travels along) and a susceptible-grouped index for the log-sum-exp. An
# evaluation is then a single pass over rows with no `Dict` and a streaming
# log-sum-exp, which keeps a reverse-mode AD tape short.

"""
    ContactPairsLayout

The list of who could have infected whom that the pairwise likelihood is
evaluated over, built once with [`compile_contact_pairs`](@ref) and reused
while infection times change during inference. Each row is one ordered
(susceptible, possible infector) pair, plus, when there is a community hazard,
one row per person for infection from outside. Rows whose exposure periods do
not overlap are kept and skipped when evaluating, so one layout works for every
set of infection times with the same contact structure and the same people
infected.

`component` gives each person's group in the contact structure (their
household, or their connected part of a contact network), numbered
`1:ncomponents`. [`pairwise_surv_loglik_by_component`](@ref) uses it to split
the likelihood by group, for a sampler that updates infection times one group
at a time.
"""
struct ContactPairsLayout{
        V_is_ext <: AbstractVector,
        V_sus_row_ranges <: AbstractVector,
        V_sus <: AbstractVector,
        V_infector <: AbstractVector,
        V_contact_index <: AbstractVector,
        V_sus_unique <: AbstractVector,
        V_sus_row_order <: AbstractVector,
        V_no_rows <: AbstractVector,
        V_component <: AbstractVector,
        V_route <: AbstractVector,
        V_sus_position <: AbstractVector,
        V_infector_ptr <: AbstractVector,
        V_infector_rows <: AbstractVector,
    }
    sus::V_sus                       # row r → susceptible host id
    infector::V_infector                  # row r → infector host id (0 = external)
    contact_index::V_contact_index             # row r → position of sus in the infector's contact list (0 = none)
    is_ext::V_is_ext
    sus_unique::V_sus_unique                # susceptibles that have ≥1 row
    sus_row_ranges::V_sus_row_ranges            # row indices in `sus_row_order`
    sus_row_order::V_sus_row_order             # row indices, susceptible-grouped
    no_rows::V_no_rows                   # hosts not conditioned on that have no row
    external::Bool
    explain_index::Bool                    # whether index cases got an external row too
    nhosts::Int                            # population the layout was compiled for
    component::V_component                 # host → connected-component id (1:ncomponents)
    ncomponents::Int                       # number of connected components of the contact structure
    route::V_route                     # row r → transmission route (always 1 with a single route)
    sus_position::V_sus_position              # host → index into `sus_unique` (0 = no rows)
    infector_ptr::V_infector_ptr              # infector i's rows: infector_rows[infector_ptr[i]:infector_ptr[i + 1] - 1]
    infector_rows::V_infector_rows             # row indices, infector-grouped (external rows left out)
end

Base.length(L::ContactPairsLayout) = length(L.sus)

function _check_host_masks(n, is_index, infected)
    (length(is_index) == n && length(infected) == n) || throw(
        ArgumentError(
            "the contact structure, is_index and infected must cover the same hosts"
        )
    )
    return nothing
end

# The 1:ncomponents grouping of a contact structure, so that
# `pairwise_surv_loglik_by_component` can attribute rows to the household or
# network component they fall in. A membership vector's labels are already the
# components; an adjacency list needs its connectivity found, undirected,
# because a susceptible and its possible infectors must be updated together
# whichever way the edge between them points.
function _structure_components(membership::AbstractVector{<:Integer})
    ids = Dict{Int, Int}()
    component = Vector{Int}(undef, length(membership))
    for i in eachindex(membership)
        component[i] = get!(ids, membership[i], length(ids) + 1)
    end
    return component, length(ids)
end

function _structure_components(contacts::AbstractVector{<:AbstractVector{<:Integer}})
    n = length(contacts)
    parent = collect(1:n)
    function _root(x)
        while parent[x] != x
            parent[x] = parent[parent[x]]
            x = parent[x]
        end
        return x
    end
    for i in 1:n, j in contacts[i]
        1 <= j <= n || continue
        ri, rj = _root(i), _root(j)
        ri == rj || (parent[ri] = rj)
    end
    ids = Dict{Int, Int}()
    component = Vector{Int}(undef, n)
    for i in 1:n
        component[i] = get!(ids, _root(i), length(ids) + 1)
    end
    return component, length(ids)
end

# Group rows by susceptible for the per-susceptible log-sum-exp, and wrap up.
# Hosts that are explained (all of them with a community hazard, all but the
# index cases without one) and have no possible infector are listed apart, because
# an infection of one has zero density.
function _contact_pairs_layout(
        sus, infector, contact_index, is_ext, external, explain_index,
        conditioned, n, component, ncomponents, route
    )
    n_rows = length(sus)
    sus_row_order = sortperm(sus)
    sus_unique = Int[]
    sus_row_ranges = UnitRange{Int}[]
    if n_rows > 0
        s_prev = sus[sus_row_order[1]]
        push!(sus_unique, s_prev)
        range_lo = 1
        for k in 2:n_rows
            s_k = sus[sus_row_order[k]]
            if s_k != s_prev
                push!(sus_row_ranges, range_lo:(k - 1))
                push!(sus_unique, s_k)
                range_lo = k
                s_prev = s_k
            end
        end
        push!(sus_row_ranges, range_lo:n_rows)
    end
    has_rows = falses(n)
    has_rows[sus_unique] .= true
    no_rows = [j for j in 1:n if !has_rows[j] && !conditioned[j]]
    sus_position = zeros(Int, n)
    sus_position[sus_unique] = eachindex(sus_unique)
    infector_ptr = zeros(Int, n + 1)
    for r in 1:n_rows
        is_ext[r] || (infector_ptr[infector[r] + 1] += 1)
    end
    infector_ptr[1] = 1
    cumsum!(infector_ptr, infector_ptr)
    infector_rows = Vector{Int}(undef, infector_ptr[end] - 1)
    fill_at = infector_ptr[1:n]
    for r in 1:n_rows
        is_ext[r] && continue
        i = infector[r]
        infector_rows[fill_at[i]] = r
        fill_at[i] += 1
    end
    return ContactPairsLayout(
        sus, infector, contact_index, is_ext, sus_unique,
        sus_row_ranges, sus_row_order, no_rows, external, explain_index, n,
        component, ncomponents, route, sus_position, infector_ptr, infector_rows
    )
end

"""
    ConditionOn

How the likelihood conditions on the index case: which people are taken as
given rather than explained by transmission within the contact structure, where
the community hazard does not explain them. [`RecruitedIndex`](@ref) and
[`EarliestInfected`](@ref) are the two supplied; a rule of your own needs only
a [`condition_mask`](@ref EpiBranch.condition_mask) method.
"""
abstract type ConditionOn end

"""
    RecruitedIndex()

Condition on the recruited index cases, `data.is_index`, as recorded.

Only those people are taken as given. Co-primary cases infected from outside at
about the same time are assumed to come from transmission within the contact
structure unless the model has a community hazard.
"""
struct RecruitedIndex <: ConditionOn end

"""
    EarliestInfected()

Condition on whichever person in each connected part of the contact structure
(each household, for households) has the earliest `infection_time`, and on the
lowest person number on a tie. The choice is recomputed from `data` on every call.
Only one person per group is taken as given.
"""
struct EarliestInfected <: ConditionOn end

"""
    condition_mask(rule::ConditionOn, data::InfectionLayer) -> AbstractVector{Bool}

Which people `rule` conditions on: a vector shaped like `data.is_index`, `true`
for each conditioned person and `false` elsewhere. One method per rule.
"""
condition_mask(::RecruitedIndex, data::InfectionLayer) = data.is_index

# The structure whose connected parts are the groups of a layer.
_component_structure(data::InfectionLayer) = contact_structure(data)
function condition_mask(::EarliestInfected, data::InfectionLayer)
    component, _ = _structure_components(_component_structure(data))
    n = length(component)
    earliest_time = Dict{Int, eltype(data.infection_time)}()
    earliest_host = Dict{Int, Int}()
    for i in 1:n
        t = data.infection_time[i]
        isnan(t) && continue
        c = component[i]
        if !haskey(earliest_time, c) || t < earliest_time[c]
            earliest_time[c] = t
            earliest_host[c] = i
        end
    end
    is_earliest = falses(n)
    is_earliest[collect(values(earliest_host))] .= true
    return is_earliest
end

"""
    compile_contact_pairs(membership::AbstractVector{<:Integer}, is_index, infected; external_hazard = 0.0, seeded = nothing)
    compile_contact_pairs(contacts::AbstractVector{<:AbstractVector{<:Integer}}, is_index, infected; external_hazard = 0.0, seeded = nothing)
    compile_contact_pairs(data::InfectionLayer; external_hazard = 0.0, condition_on = RecruitedIndex())

List once who could have infected whom, as a [`ContactPairsLayout`](@ref) to
reuse across likelihood evaluations during inference.

The contact structure is either a membership vector, where people sharing a
label can all infect one another (such as households), or a list of contacts,
where `contacts[i]` lists the people `i` can infect (a directed network; list
each contact both ways for an undirected one). A person's possible infectors
are their household members or the people listing them. A contact listed twice
counts as two separate contacts.

`infected` is true for each person infected in every set of infection times
the layout will be used with (their infection time may still be imputed). Only
infected people can infect others. `is_index` marks people infected from
outside, whom the likelihood takes as given and who appear only as infectors.

`external_hazard` is the community hazard the layout will be evaluated with.
With none (the default, `0.0`) the likelihood conditions on the `is_index`
people. With one, every infection is explained and each person gets an extra
row for infection from outside, index cases included, unless the source has
nothing infectious before the first case to explain one (as with
`MassActionHazard`), in which case index cases stay conditioned on. Evaluate the
layout with the same `external_hazard`.

The single-argument form reads the contact structure from `data` with
[`contact_structure`](@ref EpiBranch.contact_structure) and takes as infected
everyone with a non-`NaN` `infection_time`. `condition_on`, a
[`ConditionOn`](@ref) rule, says which people it takes as given where index
cases are not explained.

`seeded`, a mask like `is_index`, marks chosen initial cases. They are
conditioned on whatever the hazard, so they get no external row even when it
explains every other index case. The single-argument form reads it from
[`seeded_hosts`](@ref EpiBranch.seeded_hosts).
"""
function compile_contact_pairs(
        membership::AbstractVector{<:Integer},
        is_index::AbstractVector{Bool}, infected::AbstractVector{Bool};
        external_hazard = 0.0,
        seeded::Union{Nothing, AbstractVector{Bool}} = nothing
    )
    n = length(membership)
    _check_host_masks(n, is_index, infected)

    # Each member's contacts are the other members of the group, which the
    # adjacency method handles. A stable sort by label groups the members and
    # avoids a bucket for every possible label.
    order = sortperm(membership)
    contacts = Vector{Vector{Int}}(undef, n)
    g_lo = 1
    for k in 1:n
        if k == n || membership[order[k + 1]] != membership[order[k]]
            group = order[g_lo:k]
            for i in group
                contacts[i] = filter(!=(i), group)
            end
            g_lo = k + 1
        end
    end
    layout = compile_contact_pairs(
        contacts, is_index, infected; external_hazard, seeded
    )
    # A group has no per-edge list for a kernel to index into.
    fill!(layout.contact_index, 0)
    return layout
end

function compile_contact_pairs(
        contacts::AbstractVector{<:AbstractVector{<:Integer}},
        is_index::AbstractVector{Bool}, infected::AbstractVector{Bool};
        external_hazard = 0.0,
        seeded::Union{Nothing, AbstractVector{Bool}} = nothing
    )
    return _compile_route_pairs([contacts], is_index, infected, external_hazard, seeded)
end

# The layout over the contact lists of one or several routes, which share the
# hosts, the infected and index masks and the community hazard. Each row names
# the route of its pair; with one route that is always 1, as the single-route
# methods compile it.
function _compile_route_pairs(routes, is_index, infected, external_hazard, seeded)
    n = length(routes[1])
    for contacts in routes
        length(contacts) == n || throw(
            ArgumentError("every route's contact structure must cover the same $n hosts")
        )
    end
    _check_host_masks(n, is_index, infected)
    external = community_hazard_active(external_hazard)
    explain_index = external && _ext_explains_index(external_hazard)
    seeded === nothing || length(seeded) == n ||
        throw(ArgumentError("seeded must cover the same hosts as the contact structure"))
    # The hosts the likelihood takes as given rather than explaining: index
    # cases unless the hazard explains them, and chosen initial cases always.
    conditioned = [
        (!explain_index && is_index[j]) || (seeded !== nothing && seeded[j])
            for j in 1:n
    ]

    # Invert the out-lists of infected hosts into in-lists (compressed rows), so
    # each susceptible's possible infectors come out together, in infector order.
    inlists = map(routes) do contacts
        indeg = zeros(Int, n + 1)
        for i in 1:n
            infected[i] || continue
            for j in contacts[i]
                1 <= j <= n || throw(
                    ArgumentError(
                        "host $i lists contact $j, outside the $n hosts in the structure"
                    )
                )
                j == i || (indeg[j + 1] += 1)
            end
        end
        ptr = cumsum(indeg) .+ 1                  # in-edges of j: ptr[j]:(ptr[j+1]-1)
        src = Vector{Int}(undef, ptr[end] - 1)
        pos = Vector{Int}(undef, ptr[end] - 1)
        fill_at = ptr[1:n]
        for i in 1:n
            infected[i] || continue
            for (k, j) in enumerate(contacts[i])
                j == i && continue
                src[fill_at[j]] = i
                pos[fill_at[j]] = k
                fill_at[j] += 1
            end
        end
        (ptr, src, pos)
    end

    n_rows = 0
    for j in 1:n
        conditioned[j] && continue
        n_rows += external
        for (ptr, _, _) in inlists
            n_rows += ptr[j + 1] - ptr[j]
        end
    end
    sus = Vector{Int}(undef, n_rows)
    infector = Vector{Int}(undef, n_rows)
    contact_index = Vector{Int}(undef, n_rows)
    is_ext = Vector{Bool}(undef, n_rows)
    route = Vector{Int}(undef, n_rows)
    r = 0
    for j in 1:n
        conditioned[j] && continue
        if external
            r += 1
            sus[r] = j
            infector[r] = 0
            contact_index[r] = 0
            is_ext[r] = true
            route[r] = 1
        end
        for (ρ, (ptr, src, pos)) in enumerate(inlists), e in ptr[j]:(ptr[j + 1] - 1)
            r += 1
            sus[r] = j
            infector[r] = src[e]
            contact_index[r] = pos[e]
            is_ext[r] = false
            route[r] = ρ
        end
    end
    component, ncomponents = _structure_components(_merged_structure(routes))
    return _contact_pairs_layout(
        sus, infector, contact_index, is_ext, external, explain_index,
        conditioned, n, component, ncomponents, route
    )
end

# The contacts of each host over every route, as one adjacency list, for the
# components of the per-component likelihood.
_merged_structure(routes) = length(routes) == 1 ? routes[1] :
    [reduce(vcat, (route[i] for route in routes)) for i in eachindex(routes[1])]

function compile_contact_pairs(
        data::InfectionLayer; external_hazard = 0.0,
        condition_on::ConditionOn = RecruitedIndex()
    )
    infected = .!isnan.(data.infection_time)
    return compile_contact_pairs(
        contact_structure(data), condition_mask(condition_on, data), infected;
        external_hazard, seeded = seeded_hosts(data)
    )
end

"""
    seeded_hosts(data::InfectionLayer) -> Union{Nothing, AbstractVector{Bool}}

The hosts chosen as initial cases, which the likelihood takes as given even
when a community hazard explains every other infection. The default returns
`nothing`, for a layer that records none. A layer type that records them
returns a vector with the same shape as `data.is_index`.
"""
seeded_hosts(::InfectionLayer) = nothing

"""
    seeded_column(state::SimulationState) -> Vector{Bool}

Which of the people of a simulation were chosen as initial cases.
"""
seeded_column(state::SimulationState) =
    Bool[get(ind.state, :seeded, false) for ind in individuals(state)]

# A layer's `seeded` column over `n` hosts, none seeded where it is not given.
_seeded_mask(::Nothing, n) = fill(false, n)
function _seeded_mask(seeded, n)
    length(seeded) == n ||
        throw(ArgumentError("the contact structure and seeded must cover the same hosts"))
    return Vector{Bool}(seeded)
end
