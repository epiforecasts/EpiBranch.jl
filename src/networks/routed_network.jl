# ── A network with several transmission routes ───────────────────────
#
# `NetworkProcess` gives every edge the same status: one kernel, one infectious
# window, so anything that closes the window cuts all transmission at once. That
# is the wrong shape for the most ordinary control measure there is. Someone who
# self-isolates stops mixing in the community and goes on infecting the people
# they live with, and often infects them more.
#
# `RoutedNetwork` separates the edges into routes. Each route is a
# `RouteWindow` with its own contact-interval kernel, adjacency and set of
# ending states, so isolation can cut one route and leave another running.

"""
    RoutedNetwork(windows; from = nothing, introductions = nothing, n = nothing)

Transmission over a contact network with several routes, such as household and
community, each with its own contacts, timing and response to control
measures. Isolation can then end a case's community transmission while they go
on infecting the people they live with.

# Example

Households as fully connected groups, community contact as a sparser network
over the same people. Self-isolation ends community transmission and leaves the
household route running. In this example `household_adjacency` and
`community_adjacency` are contact lists, one vector of people per person:

```julia
using EpiBranch, Distributions

household = RouteWindow(:household; until = (:recovered,),
    kernel = Weibull(1.5, 3.0), reach = household_adjacency)
community = RouteWindow(:community; until = (:recovered,),
    kernel = Exponential(12.0), reach = community_adjacency)

model = ModelSpec(RoutedNetwork([household, community]);
    progression = [Transition(:recovered; from = :infection, delay = 7.0,
        terminal = true)],
    interventions = [OnRoutes(Isolation(delay = Exponential(2.0), duration = 7.0),
        (:community,))],
    attributes = clinical_presentation(incubation_period = LogNormal(1.0, 0.3)))
```

Because the isolation is wrapped in `OnRoutes` for the community route only, a case who
isolates keeps infecting their household to the end of their infectious
period, as self-isolation at home does. Each route's kernel describes
transmission as if the case were never removed; the realised number of
secondary cases falls according to which routes isolation cuts. A model like
this one can be simulated but not fitted: `loglikelihood` throws an `ArgumentError`
for an `OnRoutes`-wrapped intervention because the infection-layer likelihood
records no removal stretch per route.

# Routes

`windows` is a collection of [`RouteWindow`](@ref)s, each with:

- `reach`: the route's contact list (`reach[i]` lists the people `i` can
  infect on this route), so different routes can connect different pairs of the
  same people. A route whose contacts are cheaper to sample than to list, such
  as a spatial kernel over a large population or contact with everyone in an
  area, can instead have a `reach` that proposes its own: a value with
  [`EpiBranch.proposes_own_contacts`](@ref) true, and methods for
  [`EpiBranch.propose_along`](@ref) and [`EpiBranch.route_pair_kernel`](@ref).
  Its `kernel` is then unused (pass `kernel = nothing`), because such a `reach`
  times its own contacts;
- `kernel`: the contact interval along those contacts, in days, in any of the
  forms [`NetworkProcess`](@ref) accepts (one distribution, a function
  `(infector, susceptible) -> Distribution`, a [`PairKernel`](@ref), or a
  per-contact vector parallel to `reach`). A `PairKernel` that reads people's
  records lists them in its `watches`, and only the routes reading a record
  that changes have their contacts redrawn;
- `until`: the states that end transmission on this route, so one route can be
  cut and another left alone;
- `from`: when the route's infectiousness starts. The default, `nothing`, takes
  the model's `from` or, if that is also `nothing`, the start the progression
  implies (`:infectious` when a latent period produces it). Name `:infection`
  for a route infectious from the moment of infection, or a later state for one
  that starts later, such as a funeral route from `:died`;
- `contacts_from`: when the route's contacts become the case's contacts for
  tracing. Leave it at `:infection` for standing relationships; give a funeral
  route `contacts_from = :died` so its contacts are traced only once the
  funeral has happened;
- `traceable`: the probability that a case can name a contact on this route.
  Contact tracing reaches only named contacts. Keep the default `1.0` for
  people a case can always name, such as their household, and lower it for
  casual contact.

All routes cover the same people, so every adjacency `reach` must have the
same length. `n`, the number of nodes, is read from one of those lists when
any route has one, and must agree with it if given; with no adjacency
list anywhere, because every route proposes its own contacts, pass `n`
yourself. `introductions` is as for [`NetworkProcess`](@ref).

A route that proposes its own contacts is traced on what it actually
proposed, read back from the same call `propose_along` made for
transmission, rather than a fresh walk of its full reach: tracing and
transmission then never disagree about who a case's contacts were, and
tracing costs nothing beyond what proposing already paid.

Whether a case names a given contact is decided once, when the case's
contacts are passed to tracing. A contact reachable on several routes is
named with the highest of those routes' `traceable` probabilities, and can be
traced from the earliest `contacts_from` time among the routes that name
them; for example, with `traceable = 0.2` on the community route, a case can
name one community contact in five but everyone they live with, including
household members they also meet in the community. The intervention then traces a named contact with
its own probability, so the two multiply.

A case infected on one of these routes records the route's `name` in its
`:infection_route`, a community introduction (`IntroductionHazard`) records
`:external`, and an arrival from `IntroducedCases` records `:arrival`. All
appear in [`linelist`](@ref), so cases can be broken down by setting.

As for [`NetworkProcess`](@ref), each node is created only once a route
proposes a contact with it or an intervention reaches it. Run time scales
with the number of people reached. A route for which `reach` proposes its own contacts reads a target's
susceptibility directly, rather than through the race, so it should realise
the target first with [`EpiBranch.realise!`](@ref)`(state, target_id)` where it does.
"""
struct RoutedNetwork{W <: AbstractVector, I <: Tuple} <: TransmissionModel
    windows::W                       # RouteWindows; each `reach` is an adjacency list
    from::Union{Symbol, Nothing}     # override the derived infectious start
    introductions::I                 # IntroducedCases and IntroductionHazard
    n::Int                           # node count, shared by every route
end

function RoutedNetwork(
        windows::AbstractVector{<:RouteWindow};
        from = nothing, introductions = nothing, n = nothing, kwargs...
    )
    _reject_removed_keywords("RoutedNetwork", kwargs)
    isempty(windows) && throw(ArgumentError("RoutedNetwork needs at least one route"))
    for w in windows
        if proposes_own_contacts(w.reach)
            w.kernel === nothing || throw(
                ArgumentError(
                    "route :$(w.name) proposes its own contacts, so its `kernel` is " *
                        "unused; pass `kernel = nothing`"
                )
            )
        else
            w.reach isa AbstractVector{<:AbstractVector{<:Integer}} || throw(
                ArgumentError(
                    "route :$(w.name) must carry an adjacency list, or a `reach` " *
                        "that proposes its own contacts (see `proposes_own_contacts`)"
                )
            )
        end
    end
    adjacency_lengths = [
        length(w.reach) for w in windows
            if w.reach isa AbstractVector{<:AbstractVector{<:Integer}}
    ]
    if isempty(adjacency_lengths)
        n === nothing && throw(
            ArgumentError(
                "RoutedNetwork needs `n`, the number of nodes, when no route's " *
                    "`reach` is an adjacency list to read it from"
            )
        )
    else
        all(==(first(adjacency_lengths)), adjacency_lengths) || throw(
            ArgumentError(
                "every route's adjacency must cover the same nodes (got lengths " *
                    "$(join(adjacency_lengths, ", ")))"
            )
        )
        (n === nothing || n == first(adjacency_lengths)) || throw(
            ArgumentError(
                "n = $n does not match the $(first(adjacency_lengths)) nodes the " *
                    "adjacency lists cover"
            )
        )
        n = first(adjacency_lengths)
    end
    # A route's kernel accepts the same forms as `NetworkProcess`'s edge
    # kernel; a per-edge vector is validated and normalised against this
    # route's own adjacency. A route that proposes its own contacts has no
    # kernel to validate.
    windows = [_validate_route_kernel(w) for w in windows]
    intros = validate_introductions(introductions, n)
    # A model-level start applies to every route that leaves its own unset, so
    # the stored routes are the ones the simulation runs and `window_open` on
    # them agrees with it.
    if from !== nothing
        windows = [_start_unset(w, from) for w in windows]
    end
    return RoutedNetwork(windows, from, intros, n)
end

function _time_type(m::RoutedNetwork)
    return mapreduce(
        w -> _kernel_time_type(w.kernel), promote_type, m.windows;
        init = _external_time_type(_external_hazard(m))
    )
end

# A route that leaves its start unset takes `from`.
function _start_unset(w::RouteWindow, from)
    w.window.from === nothing || return w
    return RouteWindow(
        w.name, InfectiousWindow(from, w.window.until), w.kernel, w.reach,
        w.contacts_from, w.traceable
    )
end

# Validate and normalise a route's kernel against its own adjacency, exactly
# as `NetworkProcess` does for its edge kernel.
function _validate_route_kernel(w::RouteWindow)
    return RouteWindow(
        w.name, w.window,
        _validate_kernel(w.kernel, w.reach; route = w.name), w.reach,
        w.contacts_from, w.traceable
    )
end

population_size(::RoutedNetwork) = NoPopulation()
# The race honours a `stopping_rules` entry, or an explicit `max_cases` or
# `max_generations` of any value. It leaves the defaults of those two keywords
# off. An existing run over the fixed network therefore continues to extinction
# or `max_time` unless a cap is explicitly asked for (`_resolve_caps`).
honours_termination_controls(::RoutedNetwork) = false

# Each route closes independently at the earliest of its own `until` states
# (see `warn_uncovered_terminal_states` in EpiBranch's branching_process.jl),
# so a terminal state missing from one route's `until` leaves that route open
# even if every other route covers it.
function validate_process_windows(m::RoutedNetwork, progression)
    for w in m.windows
        warn_uncovered_terminal_states(w.window.until, progression; route = w.name, from = w.window.from)
    end
    return nothing
end

supplies_contacts(::RoutedNetwork) = true

# Contacts for tracing come from `route_contacts`. A route that
# proposes its own contacts has nothing in `w.reach[i]`. Its neighbours are
# those `propose_along` proposed (see `_TracedProposals`).
function _route_contacts(
        routes, interventions, ind::Individual, i::Integer,
        rng::AbstractRNG
    )
    return route_contacts(
        routes, interventions, ind, i, rng
    ) do w, route_targets, i
        return proposes_own_contacts(route_targets) ?
            get(route_targets.proposed, i, Int[]) : w.reach[i]
    end
end

function Base.show(io::IO, m::RoutedNetwork)
    routes = join([":$(w.name)" for w in m.windows], ", ")
    return print(
        io, "RoutedNetwork(nodes=$(m.n), routes=[$routes]",
        community_hazard_active(_external_hazard(m)) ? ", introductions=$(m.introductions))" : ")"
    )
end

function simulate_once(model::RoutedNetwork, sim_opts::SimOpts; kwargs...)
    return _simulate_routed(model, nothing, sim_opts; kwargs...)
end

# `background` is a `BackgroundHazard` a model with routes of its own carries
# (see `NetworkProcess`), or `nothing`.
function _simulate_routed(
        model::RoutedNetwork, background, sim_opts::SimOpts; interventions, attributes,
        progression, observation, recorder, rng
    )
    # Every route that did not name its own start takes the model's, or the one
    # the progression implies, so a latent period delays all of them together.
    derived = resolved_from(model.from, progression)
    Tobs = _community_end(model)

    state = new_state(model, progression, attributes, rng; interventions)
    lazily_populate!(state, model.n, interventions)

    check_finite_community_end(_external_hazard(model), Tobs)

    windows = [_start_unset(w, derived) for w in model.windows]
    # A route that proposes its own contacts records what it proposed only
    # when something reads them back: tracing, or an intervention whose
    # proposed actions need them (`_apply_case_actions!` also reaches a
    # case's contacts via `_route_contacts`). Interventions never change
    # over a run, so this is decided once.
    tracing = any(_reads_contacts, interventions)
    routes = Tuple((w, _route_targets(w, tracing, state)) for w in windows)

    sellke_race!(
        state, collect(1:model.n), rng, sim_opts;
        routes = routes, interventions = interventions,
        watches = Tuple(watched_records(w.kernel) for w in windows),
        projections = Tuple(kernel_projection(w.kernel) for w in windows),
        risks = transmission_risks(model), recorder = recorder,
        seed! = (best, members, r) -> begin
            _seed_network!(
                best, members, state, _external_hazard(model), sim_opts.n_initial, Tobs, r;
                initial_cases = sim_opts.initial_cases,
                n_initial_given = sim_opts.n_initial_given
            )
            seed_observed_cases!(best, sim_opts)
        end,
        introduction = _race_introduction(model),
        arrivals = introduction_arrivals(model, sim_opts, rng),
        introduced = _find_introduction(IntroducedCases, model),
        background = _background_run(background),
        seeded = sim_opts.initial_cases,
        contacts = (inf, st) -> _route_contacts(
            routes, interventions, individuals(st)[inf], inf, st.rng
        )
    )

    apply_observation!(observation, state, rng)
    return state
end

# One route's targets (infected neighbours included; `HostImmunity` holds them
# back until they are susceptible again), each with the kernel of that route resolved for
# the pair: a shared distribution, a per-edge vector, a covariate callable or a
# `PairKernel`, exactly as `NetworkProcess` resolves its edge kernel (see
# `_resolve_kernel`). A `reach` that proposes its own contacts is wrapped so
# that what it proposes can be read back for tracing (`_TracedProposals`).
function _route_targets(w::RouteWindow, tracing::Bool, state = nothing)
    if proposes_own_contacts(w.reach)
        # A route no contact can be traced on has nothing to record.
        traced = tracing && !(w.traceable isa Real && w.traceable <= 0)
        return _TracedProposals(_built_reach(w.reach, w, state), traced)
    end
    adjacency, kernel = w.reach, w.kernel
    return (inf, st) -> (
        (nb, _resolve_kernel(kernel, nb, inf, pos, st, w.window.from))
            for (pos, nb) in enumerate(adjacency[inf])
    )
end

# A route whose `reach` proposes its own contacts, rather than listing them,
# has nothing for `_route_contacts` to read `w.reach[i]` from. Wrapping it
# records each infector's own proposals as they are made, so tracing reads
# back exactly the contacts transmission considered, at no extra cost beyond
# that one call: a fresh walk of the reach, which such a `reach` exists to
# avoid, would reintroduce the per-case cost it is meant to spare. Recording
# is skipped unless some intervention traces, because nothing else reads it.
struct _TracedProposals{R}
    reach::R
    proposed::Dict{Int, Vector{Int}}
    tracing::Bool
end
_TracedProposals(reach, tracing::Bool) = _TracedProposals(reach, Dict{Int, Vector{Int}}(), tracing)

proposes_own_contacts(::_TracedProposals) = true
route_pair_kernel(t::_TracedProposals, infector_id, target_id, state) =
    route_pair_kernel(t.reach, infector_id, target_id, state)
pending_beyond(t::_TracedProposals, state, reinfects::Bool) =
    pending_beyond(t.reach, state, reinfects)
resumable_route(t::_TracedProposals) = resumable_route(t.reach)
# The redraw must propose through `t`, not `t.reach`. `t.reach`'s own
# `resume_route!` calls `propose_along` on whatever object it is given, so
# passing `t` here routes the redraw to `t`'s `propose_along` method. That
# method records it in `t.proposed`, for tracing to read back.
resume_route!(t::_TracedProposals, race, ri, old_max_time, traits) =
    resume_route!(t.reach, race, ri, old_max_time, traits, t)

function propose_along(
        t::_TracedProposals, infector_id, state, open_t, close_t, capped, traits
    )
    contacts = propose_along(t.reach, infector_id, state, open_t, close_t, capped, traits)
    if t.tracing
        contacts = collect(contacts)
        # A resumed redraw (`resume_route!`) opens this infector
        # again, from where the previous call left off, so a second call here
        # adds to what the first already recorded rather than replacing it.
        append!(
            get!(t.proposed, infector_id, Int[]),
            (id for (id, _) in contacts if id != infector_id)
        )
    end
    return contacts
end

supports_initial_cases(::RoutedNetwork) = true

function validate_initial_cases(model::RoutedNetwork, opts::SimOpts)
    return validate_initial_case_ids(opts, model.n)
end

introductions(m::RoutedNetwork) = m.introductions
host_count(m::RoutedNetwork) = m.n

function _initialise_observed(process::RoutedNetwork, cases::AbstractDataFrame; kwargs...)
    return _initialise_observed_hosts(process, cases; kwargs...)
end
