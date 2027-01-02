# ── NetworkProcess ───────────────────────────────────────────────
#
# A network whose transmission is driven by contact *rates* rather than a
# coin flip per edge. Each graph edge has a contact-interval kernel
# (Kenah 2011): the time from an infector becoming infectious to its
# infectious contact with a graph neighbour is drawn from that kernel, and
# transmission happens only while the infector is inside its infectious
# window, which `progression` opens at `from` and closes at the
# earliest of the `until` states. This is `HouseholdProcess` with the graph
# neighbours playing the role of the household clique: the same
# continuous-time (Sellke) race, run once over every node with each node's
# graph neighbours as its contacts.
#
# Because transmission is a hazard racing removal, closing a node's
# infectious window early (recovery, isolation) genuinely curtails onward
# transmission, which a coin flip per edge cannot represent.

# The contacts of person `i` as a vector of `Int`.
_contacts(adjacency::Vector{Vector{Int}}, i) = adjacency[i]
_contacts(adjacency, i) = Int.(adjacency[i])

"""
    NetworkProcess(adjacency, kernel; from = nothing,
                   until = (:recovered, :died, :isolated), introductions = nothing,
                   calendar = nothing, mixing = nothing, background = nothing)

Transmission over a fixed contact network: who can infect whom is set by the
network, and each infectious person infects a neighbour after a random delay,
provided they are still infectious by then. Ending someone's infectious period
early (recovery, isolation) therefore cuts their onward transmission.

The network is the whole population. `adjacency[i]` lists the people person
`i` is in contact with (numbered from 1). `adjacency` can be any
`AbstractVector` of integer vectors, including a lazily filled one. It is kept
as given and must not be changed afterwards. The simulation reads a
person's contacts only when they become infectious or an intervention lists
their contacts. A per-edge kernel needs a stored network, because construction
checks it against every person's contacts. The likelihood functions also need a
stored network.

`kernel` is the **contact interval**, the delay in days from a person becoming
infectious to their infecting contact with a neighbour. It can be:

- one distribution shared by every contact, continuous such as
  `Exponential(2.0)` (mean 2 days) or discrete such as `Geometric(0.3)` (a
  whole number of days);
- a function `(infector, susceptible) -> Distribution` of the two people's
  numbers, for covariates that change transmission between particular pairs;
- a [`PairKernel`](@ref), which can also use the infector's infection time
  (for calendar-time effects) and each person's attributes and history;
- a vector of vectors parallel to `adjacency`, with `kernel[i][k]` the
  distribution for person `i`'s `k`-th listed neighbour.

The natural history is a `progression` of `Transition`s attached with a
[`ModelSpec`](@ref), as for `HouseholdProcess`. A latent period is
`Transition(:infectious; from = :infection, delay = …)` and the infectious
period ends with a terminal removal transition; onset, testing and the rest are
further transitions that the line list reports. `from` is the state from which
the contact interval is measured. Left as `nothing`, it is `:infectious` when a
latent period produces that state and `:infection` otherwise. `until` names
the states that end the infectious period, so adding a
`Transition(:isolated, …)` cuts onward transmission.

`introductions` feeds the run from outside the network: an
[`IntroducedCases`](@ref), whose cases each infect a node chosen at random, an
[`IntroductionHazard`](@ref), the rate per person per day at which a node is
infected from outside (which can differ between nodes), or a tuple of both. The
hazard acts only until its `until` day, which must be finite.

`calendar`, a [`Steps`](@ref) or [`Seasonal`](@ref) schedule or a function
`t -> multiplier`, scales every contact's rate by its value on the calendar
day, as the `calendar` of a [`PairKernel`](@ref) does. It is built into the
kernel, so `kernel` must be a distribution, a function of the pair or a
`PairKernel` without a calendar of its own.

`mixing` adds transmission between people who are not listed contacts, and
`background` a hazard on each person that does not depend on who is infectious:

- `mixing` is a [`NetworkMixing`](@ref): mass action among everyone, by the
  `mixing_by` attributes and `rate` of a [`MixingProcess`](@ref), run beside the listed
  contacts, with their hazards adding. Its `keep` function of the infector, the
  target and the day lets the rate depend on both people and the time. It draws its
  contacts per contact rather than per pair, as a `MixingProcess` does. The infectious
  window and the interventions that close it are those of the network, and `calendar`
  does not apply to it. A person infected this way has `:infection_route = :mixing`, and
  one infected along a listed contact has `:network`. Contact tracing reaches listed
  contacts only.
- `background` is a [`BackgroundHazard`](@ref).

With `mixing` every person is created, to read their groups. Otherwise each node is created
only once an infectious neighbour proposes it a contact
or an intervention reaches it (contact tracing reaches every neighbour,
infected or not), drawing its population characteristics from the same
per-person streams used for every other draw. Run time scales with
the number of people the outbreak reaches. [`EpiBranch.realise!`](@ref) creates the rest of
the population after a run, for the characteristics of people the
outbreak never reached.

# Example

```julia
using EpiBranch, Distributions
adjacency = [[2, 5], [1, 3], [2, 4], [3, 5], [4, 1]]   # ring of 5 people
model = ModelSpec(NetworkProcess(adjacency, Exponential(2.0));
    progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)])
```
"""
struct NetworkProcess{A <: AbstractVector{<:AbstractVector{<:Integer}}, K, I <: Tuple, N, M, B} <: FixedPopulationProcess
    adjacency::A                     # adjacency[i] = graph neighbours of node i
    edge_kernel::K                   # contact interval: shared, callable, or per-edge
    window::InfectiousWindow{N}
    introductions::I                 # IntroducedCases and IntroductionHazard
    mixing::M                        # NetworkMixing beside the adjacency, or nothing
    background::B                    # BackgroundHazard, or nothing
end

function NetworkProcess(
        adjacency::AbstractVector{<:AbstractVector{<:Integer}},
        kernel;
        from = nothing,
        until = (:recovered, :died, :isolated),
        introductions = nothing,
        calendar = nothing, mixing = nothing, background = nothing, kwargs...
    )
    _reject_removed_keywords("NetworkProcess", kwargs)
    edge_kernel = _validate_kernel(_with_calendar(kernel, calendar), adjacency)
    intros = validate_introductions(introductions, length(adjacency))
    mixing isa Union{Nothing, NetworkMixing} || throw(
        ArgumentError("`mixing` must be a NetworkMixing or nothing, not $(typeof(mixing))")
    )
    background isa Union{Nothing, BackgroundHazard} || throw(
        ArgumentError(
            "`background` must be a BackgroundHazard or nothing, not $(typeof(background))"
        )
    )

    return NetworkProcess(
        adjacency, edge_kernel, InfectiousWindow(from, until), intros, mixing, background
    )
end

"""
    NetworkProcess(A::AbstractMatrix, kernel; kwargs...)

Build a `NetworkProcess` from an adjacency matrix: a nonzero `A[i, j]`
means persons `i` and `j` are in contact (in both directions). Every contact
shares `kernel`; the matrix records only who is in contact, and its values do
not set per-contact rates.
"""
function NetworkProcess(A::AbstractMatrix, kernel; kwargs...)
    n = size(A, 1)
    size(A, 2) == n || throw(
        ArgumentError(
            "adjacency matrix must be square, got $(size(A))"
        )
    )
    adjacency = [Int[] for _ in 1:n]
    for i in 1:n, j in (i + 1):n

        if !iszero(A[i, j]) || !iszero(A[j, i])
            push!(adjacency[i], j)
            push!(adjacency[j], i)
        end
    end
    return NetworkProcess(adjacency, kernel; kwargs...)
end

function _time_type(m::NetworkProcess)
    return promote_type(_kernel_time_type(m.edge_kernel), _external_time_type(_external_hazard(m)))
end

# The population is the graph; there is no separate finite susceptible pool.
population_size(::NetworkProcess) = NoPopulation()
host_count(m::NetworkProcess) = length(m.adjacency)
introductions(m::NetworkProcess) = m.introductions

# A node's contacts are its graph neighbours, so contact tracing has a set to
# act along here (see `trace_contacts!`).
supplies_contacts(::NetworkProcess) = true

function Base.show(io::IO, m::NetworkProcess)
    n = length(m.adjacency)
    n_edges = m.adjacency isa Vector{<:Vector} ? sum(length, m.adjacency; init = 0) ÷ 2 : nothing
    kstr = m.edge_kernel isa Distribution ? nameof(typeof(m.edge_kernel)) :
        m.edge_kernel isa AbstractVector ? "per-edge" : "Function"
    from = m.window.from === nothing ? "" : ", from=:$(m.window.from)"
    return print(
        io, "NetworkProcess(nodes=$n", n_edges === nothing ? "" : ", edges=$n_edges",
        ", kernel=$kstr", from, m.mixing === nothing ? "" : ", mixing",
        m.background === nothing ? "" : ", background",
        community_hazard_active(_external_hazard(m)) ? ", introductions=$(m.introductions))" : ")"
    )
end

# ── Kernel handling ──────────────────────────────────────────────────
#
# The contact-interval kernel is stored in whatever form the constructor was
# given (a shared distribution, a callable `(infector, susceptible) ->
# Distribution`, or a per-edge vector parallel to the adjacency list) and
# resolved per contact by
# `_edge_kernel(model, infector, position, neighbour, state, from)`.
# `position` is the index of the neighbour in `adjacency[infector]`. The caller
# has already read that neighbour, so resolving a kernel never reads the
# adjacency again.
# These take the adjacency list, so a `RoutedNetwork` route can pass its own
# `reach`. `route` names that route in an error message; a model with one
# kernel leaves it off.

# A shared distribution is used as-is; a per-edge vector is validated to line
# up with the adjacency list; anything else is taken to be a callable.
_validate_kernel(k::ContinuousUnivariateDistribution, adj; route = nothing) = k
_validate_kernel(k::DiscreteUnivariateDistribution, adj; route = nothing) = k
function _validate_kernel(k::AbstractVector{<:AbstractVector}, adj; route = nothing)
    where_ = route === nothing ? "" : "route :$route: "
    length(k) == length(adj) || throw(
        ArgumentError(
            "$(where_)per-edge kernel and adjacency must have the same number " *
                "of nodes"
        )
    )
    for i in eachindex(adj)
        length(k[i]) == length(adj[i]) || throw(
            ArgumentError(
                "$(where_)node $i: per-edge kernel and adjacency have " *
                    "different lengths"
            )
        )
    end
    return [collect(row) for row in k]
end
# A callable `(infector, susceptible) -> Distribution`.
_validate_kernel(::Nothing, adj; route = nothing) = nothing
function _validate_kernel(k, adj; route = nothing)
    (k isa Function || k isa PairKernel || !isempty(methods(k))) && return k
    where_ = route === nothing ? "" : "route :$route: "
    throw(
        ArgumentError(
            "$(where_)kernel must be a distribution, a function of the pair, a " *
                "PairKernel or a per-edge vector of distributions; got $(typeof(k))"
        )
    )
end

# The contact-interval distribution for the `pos`-th neighbour of node `i`.
# `nb` is the neighbour the caller has already read, so a lazy adjacency is not
# read again. `RoutedNetwork` resolves the kernel of a route in the same way.
function _edge_kernel(m::NetworkProcess, i::Int, pos::Int, nb, state, from)
    return _resolve_kernel(m.edge_kernel, nb, i, pos, state, from)
end
_resolve_kernel(k::ContinuousUnivariateDistribution, nb, i, pos, state, from) = k
_resolve_kernel(k::DiscreteUnivariateDistribution, nb, i, pos, state, from) = k
_resolve_kernel(k::AbstractVector, nb, i, pos, state, from) = k[i][pos]
function _resolve_kernel(k, nb, i, pos, state, from)
    return state_pair_kernel(k, i, Int(nb), state, from)
end
