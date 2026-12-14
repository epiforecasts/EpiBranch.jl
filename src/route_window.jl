# ── Transmission-route windows ───────────────────────────────────────
#
# The simplest model gives a case one infectiousness profile and one set of
# people it can reach. Real transmission is often several routes at once, each
# open over a different stretch of the case's natural history and each cut by
# different things: a community route that ends when the case isolates, a
# household route that does not, a funeral route that only opens at death.
#
# A route window is the unit that makes those one mechanism. It names the state
# at which the route's infectiousness begins, the states that end it, and the
# survival kernel timing contacts within it. Who the route reaches is the
# model's business, since only the model knows its own structure, so the window
# carries a `reach` tag that the model resolves.
#
# Keeping the censoring per-window is the point. `R` stays the intrinsic
# reproduction number a case would achieve if never removed, and the realised
# one falls out of which windows were cut and when.

"""
    RouteWindow(name; from = nothing, until = (), kernel, calendar = nothing,
                reach = name, removed_by_interventions = true,
                contacts_from = :infection, traceable = 1.0)

A route of transmission, such as community, household or funeral, with its
own start, end and timing over a case's natural history. Used with
[`RoutedNetwork`](@ref), where each route reaches a different set of
people in the network.

- `name` labels the route (`:community`, `:household`, `:funeral`, …).
- `from` is the state at which this route's infectiousness begins. `:infection`
  opens it at the infection time itself; any other state opens it at that
  state's time, following the `<state>_time` convention that
  [`Transition`](@ref) writes. The default, `nothing`, opens it at
  `:infectious` when the natural history has a step to it, otherwise at
  infection.
- `until` is the tuple of states that end the route; it closes at the
  earliest of them. A state ends only the routes that list it, so a control
  measure can end one route and leave another open.
- `removed_by_interventions` marks a route that the interventions in the model
  (isolation, or quarantine after being traced) end; see
  [`removed_by_interventions`](@ref EpiBranch.removed_by_interventions). It is
  `true` by default; set it to `false` for a route that isolation leaves open,
  such as a household.
- `kernel` is the contact interval on this route: the time in days from the
  route opening to a contact that would infect if the route were still open.
- `calendar`, a [`Steps`](@ref) or [`Seasonal`](@ref) schedule or a function
  `t -> multiplier`, scales the route's rate of transmission by its value on
  the calendar day, as the `calendar` of a [`PairKernel`](@ref) does. It is built
  into the `kernel`, which must then be a distribution, a function of the pair or
  a `PairKernel` without a calendar of its own.
- `reach` tells the model who the route reaches. `RoutedNetwork`
  needs the route's contact list here (`reach[i]` lists the people `i` can
  infect on this route); a model of your own can read another value, such as
  the default, `name`.
- `contacts_from` is the state from which the people the route reaches are the
  case's contacts, which is what contact tracing acts on. The default,
  `:infection`, suits a route over standing relationships such as a household,
  whose members are contacts however early the case is isolated. A route whose
  contacts come about through an event names that event's state, such as
  `:died` for a funeral: its contacts exist only if the event happens before the
  route is cut, and cannot be traced before it.
- `traceable` is the probability that a case can name a given contact made on
  this route, so that contact tracing can find it. People can name the people
  they live with but not the strangers they stood next to, so a household route
  might keep the default `1.0` and a community route of casual encounters take
  something much lower. `true` and `false` also work, as `1.0` and `0.0`. A
  `Distribution` or an `(rng, ind)` function is also accepted and is drawn
  for each pair of case and contact.

  Naming comes before the tracing policy: a contact is traced only if the case
  names it and [`ContactTracing`](@ref) then traces it, so the overall
  probability is `traceable` times the tracing probability. Use `traceable` for
  what the relationship allows and the tracing probability for how well the
  programme performs, and count each limit in only one of them. Each model
  applies the probability to its contacts in its own way (see
  [`RoutedNetwork`](@ref)).

# Examples

In these examples `community_contacts`, `household_contacts` and
`funeral_contacts` are contact lists, one vector of people per person.

A case that stops mixing in the community when it isolates but keeps infecting
the people it lives with:

```julia
community = RouteWindow(:community; from = :infectious,
    until = (:recovered,), kernel = Exponential(4.0), reach = community_contacts)
household = RouteWindow(:household; from = :infectious,
    until = (:recovered,), removed_by_interventions = false,
    kernel = Weibull(1.5, 3.0), reach = household_contacts)
```

Ebola transmission at funerals, a route that only opens once the case has died
and closes at burial:

```julia
funeral = RouteWindow(:funeral; from = :died, until = (:buried,),
    kernel = Exponential(1.0), contacts_from = :died, reach = funeral_contacts)
```

A case that recovers never opens the funeral route, and with
`contacts_from = :died` contact tracing also treats a survivor as having no
funeral contacts.

A community route whose contacts are mostly strangers, of whom a case can name
one in five:

```julia
community = RouteWindow(:community;
    until = (:recovered,),
    kernel = Exponential(4.0), traceable = 0.2, reach = community_contacts)
```
"""
struct RouteWindow{K, R, Tr}
    name::Symbol
    from::Union{Symbol, Nothing}
    until::Tuple
    kernel::K
    reach::R
    removed_by_interventions::Bool
    contacts_from::Symbol
    traceable::Tr

    function RouteWindow(
            name::Symbol, from::Union{Symbol, Nothing}, until::Tuple,
            kernel::K, reach::R, removed_by_interventions::Bool,
            contacts_from::Symbol, traceable
        ) where {K, R}
        traceable isa Real && !(0 <= traceable <= 1) && throw(
            ArgumentError(
                "route :$name has traceable = $traceable; it is a probability and " *
                    "must lie in [0, 1]"
            )
        )
        traceable = traceable isa Real ? Float64(traceable) : traceable
        return new{K, R, typeof(traceable)}(
            name, from, until, kernel, reach, removed_by_interventions,
            contacts_from, traceable
        )
    end
end

function RouteWindow(
        name::Symbol; from::Union{Symbol, Nothing} = nothing, until::Tuple = (),
        kernel, calendar = nothing, reach = name,
        removed_by_interventions::Bool = true,
        contacts_from::Symbol = :infection, traceable = 1.0
    )
    return RouteWindow(
        name, from, until, _with_calendar(kernel, calendar), reach, removed_by_interventions, contacts_from,
        traceable
    )
end

"""
    removed_by_interventions(route) -> Bool

Whether the interventions in the model end transmission along `route`. Such a
route stops when they remove the case (perfect isolation, or quarantine after
tracing). It is `true` for a [`RouteWindow`](@ref) unless built with
`removed_by_interventions = false`, and `false` for `nothing`, an infection from
outside the population.
"""
removed_by_interventions(w::RouteWindow) = w.removed_by_interventions
removed_by_interventions(::Nothing) = false

function Base.show(io::IO, w::RouteWindow)
    print(
        io, "RouteWindow(:", w.name, ", from=", repr(w.from),
        ", until=", w.until, ", kernel=", nameof(typeof(w.kernel))
    )
    w.removed_by_interventions || print(io, ", removed_by_interventions=false")
    w.contacts_from === :infection || print(io, ", contacts_from=:", w.contacts_from)
    w.traceable == 1 || print(io, ", traceable=", w.traceable)
    return print(io, ")")
end

"""
    window_open(individual, window)

Time (days) at which transmission by route `window` starts for a case, or
`Inf` if the case never reaches its `from` state, in which case the route
transmits nothing. A route with `from = nothing` opens when the case becomes
infectious if the natural history has that step, otherwise at infection.
"""
window_open(ind::Individual, w::RouteWindow) = _window_open(ind, _open_state(ind, w.from))

_open_state(ind::Individual, from::Symbol) = from
function _open_state(ind::Individual, ::Nothing)
    return haskey(ind.state, :infectious_time) ? :infectious : :infection
end

"""
    window_close(individual, window, interventions = ())

Time (days) at which transmission by route `window` stops for a case: the
earliest of its `until` states, or `Inf` if none has been reached. Each route
is ended separately, so the same event can end one route and leave another
open.

A route with [`removed_by_interventions`](@ref EpiBranch.removed_by_interventions) also closes when the
`interventions` remove the case for good (perfect isolation, or quarantine,
with no end); leaky or time-limited isolation acts on each contact instead. Pass
the interventions the simulation used to get the same closing time as the
simulation.
"""
function window_close(ind::Individual, w::RouteWindow, interventions = ())
    return _route_close(ind, w, interventions)
end

"""
    route_contacts(neighbours, routes, interventions, individual, i, rng)

Return the `(id, time)` contacts of case `i` that tracing can reach, for the `contacts`
function of [`sellke_race!`](@ref EpiBranch.sellke_race!). It applies each
[`RouteWindow`](@ref)'s `traceable` and `contacts_from` over `routes`, the
`(window, targets)` pairs given to `sellke_race!`. `neighbours(window, targets, i)`
returns the ids case `i` meets on a route.

A contact met on several routes is one contact, decided by a single draw
against the highest `traceable` and traced from the earliest time among the
routes that named it. Routes at exactly `0` or `1` use no random numbers.
"""
function route_contacts(
        neighbours, routes, interventions, ind::Individual, i::Integer,
        rng::AbstractRNG
    )
    T = typeof(ind.infection_time)
    ids = Int[]
    certain = T[]                      # earliest time on a route at traceable 1
    uncertain = Tuple{Int, T, Float64}[]  # (contact slot, time, traceable) in (0, 1)
    for (w, route_targets) in routes
        w.traceable isa Real && w.traceable <= 0 && continue
        if w.contacts_from === :infection
            t = T(-Inf)
        else
            t = T(get(ind.state, Symbol(w.contacts_from, :_time), Inf))
            (isfinite(t) && window_close(ind, w, interventions) > t) || continue
        end
        for nb in neighbours(w, route_targets, i)
            k = findfirst(==(nb), ids)
            if k === nothing
                push!(ids, nb)
                push!(certain, T(Inf))
                k = length(ids)
            end
            p = sample_value(w.traceable, rng, ind)
            0 <= p <= 1 || throw(
                ArgumentError(
                    "route :$(w.name) drew traceable = $p; it is a probability and " *
                        "must lie in [0, 1]"
                )
            )
            if p == 1
                certain[k] = min(certain[k], t)
            elseif p > 0
                push!(uncertain, (k, t, p))
            end
        end
    end
    named = Tuple{Int, T}[]
    for k in eachindex(ids)
        t = certain[k]
        # A draw is needed only if some uncertain route could name the neighbour
        # earlier than the certain ones already do.
        if any(e -> e[1] == k && e[2] < t, uncertain)
            u = rand(rng)
            for (slot, t_route, p) in uncertain
                slot == k && u < p && (t = min(t, t_route))
            end
        end
        t < Inf && push!(named, (ids[k], t))
    end
    return named
end
