# Routes for your own model

This page is for a continuous-time model of your own that passes routes to the simulation, and for the route types and calendar schedules it can supply. [Network models](networks.md#Several-routes-at-once) shows the built-in `RoutedNetwork`. It assumes [Writing a transmission model](writing-transmission-model.md).

## Route windows

A case can transmit over several routes at once, each open over a different stretch of its natural history and each ended by different events: a household route that lasts the whole infectious period, a community route cut short by isolation, a funeral route. A [`RouteWindow`](@ref) describes one route:

```julia
RouteWindow(name; from = nothing, until = (), kernel, reach = name,
            contacts_from = :infection, traceable = 1.0)
```

- `from` is the state at which the route's infectiousness begins. `:infection` opens it at infection; any other state opens it at that state's `<state>_time`. The default, `nothing`, takes the start the model works out from its progression. A route whose `from` state is never reached contributes nothing: a case who recovers never opens a funeral route.
- `until` names the states that end the route, which closes at the earliest of their times. A state listed by one route and not another ends only the first. This is how a control measure cuts one route and leaves another.
- `kernel` is the route's contact-interval distribution, measured from when the route opens.
- `reach` says whom the route reaches. The model turns it into the contacts of the route, because only the model knows its own structure.
- `contacts_from` is the state from which the people the route reaches count as the case's contacts for tracing. The default, `:infection`, suits a standing relationship such as a household. A funeral route sets `contacts_from = :died`, so its contacts are traced only if the funeral took place before the route was cut. This is separate from `from`: a route whose infectiousness starts at onset still reaches the same household from infection.
- `traceable` is the probability that a case can name a contact made on the route. People can name the people they live with but not strangers they stood next to. A household route therefore keeps the default `1.0`, and an anonymous community route might use `0.0`. `true` and `false` also work, as `1.0` and `0.0`.

## Traceability and contact tracing

Naming and tracing are two steps. The `traceable` value of a route is the chance that the case can identify a contact at all. The probability set on the tracing intervention (its `TraceRate`) is the chance that the programme then reaches a contact it has been told about. A contact is traced only if both succeed, and the probabilities multiply: with a community route at `traceable = 0.5` and a tracing probability of `0.8`, 40% of the contacts a case meets only in the community are traced. Set each probability for the step it describes. A limit on naming belongs in `traceable` alone; counting it again in the tracing probability would reduce tracing twice.

`traceable` is applied only by the `contacts` function the model passes to [`sellke_race!`](@ref EpiBranch.sellke_race!). [`route_contacts`](@ref EpiBranch.route_contacts) builds it from the `(window, targets)` pairs and a function returning the people a case meets on each route. A contact met on several routes is drawn once, named with the highest `traceable`, and traced from the earliest time among the routes that named it.

A sketch, with `household_targets` and `community_targets` the model's own lists of whom each route reaches:

```julia
routes = ((household, household_targets), (community, community_targets))
contacts = (inf, st) -> EpiBranch.route_contacts(
    routes, interventions, individuals(st)[inf], inf, st.rng
) do w, _, i
    return w.reach[i]
end
```

## Cutting a route by an intervention

Other states that end a route come from the natural history, but removal by an intervention cannot be read from a single recorded value: complete isolation takes a case out of transmission, while leaky isolation only reduces it, which a window cannot express. Isolation and quarantine end every route, as they end every [`Infectiousness`](@ref) window; wrap the intervention in [`OnRoutes`](@ref) to cut only the routes it names. The removal time comes from the `infectious_removal_time` of each intervention. `:isolated` in an `until` refers to a `Transition(:isolated, ...)` in the natural history instead.

Self-isolation that leaves the household open is two routes and an intervention narrowed to one of them. In the model below, each person has the three others in their household and three community contacts. Isolating on every route cuts transmission the most, and isolating on the community route alone cuts less:

```@example routes
using EpiBranch, Distributions, StableRNGs

n = 80
household_of(i) = (4 * ((i - 1) ÷ 4) + 1):(4 * ((i - 1) ÷ 4) + 4)
household_adjacency = [[j for j in household_of(i) if j != i] for i in 1:n]
community_adjacency = [[mod1(i - 7, n), mod1(i + 7, n), mod1(i + 19, n)] for i in 1:n]

household = RouteWindow(:household; until = (:recovered,),
    kernel = Weibull(1.5, 3.0), reach = household_adjacency)
community = RouteWindow(:community; until = (:recovered,),
    kernel = Exponential(12.0), reach = community_adjacency)
isolation = Isolation(delay = 1.0, duration = Inf)

function mean_final_size(interventions)
    spec = ModelSpec(RoutedNetwork([household, community]);
        progression = [Transition(:recovered; from = :infection, delay = 8.0,
            terminal = true)],
        interventions = interventions,
        attributes = clinical_presentation(incubation_period = LogNormal(0.5, 0.3),
            prob_asymptomatic = 0.0))
    return sum(simulate(spec; n_initial = 1, rng = StableRNG(s)).cumulative_cases
        for s in 1:50) / 50
end

(no_control = mean_final_size(AbstractIntervention[]),
 isolation_on_every_route = mean_final_size([isolation]),
 isolation_on_community = mean_final_size([OnRoutes(isolation, (:community,))]))
```

A case who isolates stops transmitting in the community and goes on infecting the people it lives with until the end of its infectious period.

## R and k keep their meaning

`R` remains the reproduction number a case would have if never removed; the realised number depends on which routes were cut and when. The dispersion `k` remains the dispersion of the number of secondary cases, kept separate from the length of the infectious period.

## Reading routes in your own model

A model of your own that has routes passes them to the continuous-time simulation as `(window, targets)` pairs in place of a single `from`/`until`/`targets`, turning the `reach` of each route into a function giving `(target_id, kernel)` pairs. Passing both `routes` and the single-window form is an error, because the routes would silently drop the ends of the single window. A model that passes no routes gets one window, ended by intervention removal.

The model also passes `watches`: one tuple of [`watched_records`](@ref EpiBranch.watched_records) per route, in route order, taken from the kernel of each route, and `projections`, the `EpiBranch.kernel_projection` of each route kernel. Projections let the simulation check that the rates of a kernel move only when a record it watches does:

```julia
EpiBranch.sellke_race!(
    state, members, rng, sim_opts;
    routes = routes, interventions = interventions, seed!,
    watches = Tuple(EpiBranch.watched_records(w.kernel) for (w, _) in routes),
    projections = Tuple(EpiBranch.kernel_projection(w.kernel) for (w, _) in routes),
)
```

A model with one kernel passes a tuple with one entry for each, matching the single-window form:

```julia
watches = (EpiBranch.watched_records(model.edge_kernel),)
projections = (EpiBranch.kernel_projection(model.edge_kernel),)
```

A kernel type of your own must define `EpiBranch.watched_records`, returning `()` if it reads no host record. Any other kernel type, meaning one that is not a distribution, a function of two person numbers or a `PairKernel`, is refused until it does. `kernel_projection` is optional and only lets the simulation check the declaration.

If a kernel distribution of your own can return `Inf` for a pair with no contact, make its own `rand` handle that case. [`serial_interval`](@ref) truncates only a `HazardKernel` (with `truncated(kernel, 0.0, Inf)`, which `HazardKernel` samples by inversion). It draws from any other kernel directly, so it never uses a `rand` method for `Truncated{<:MyKernel}`.

The other keywords, including `introduction` and `seeded` (needed when a model seeds chosen initial cases alongside community introductions), are described in the [`EpiBranch.sellke_race!`](@ref) docstring.

Without `watches`, the rates of every route are treated as fixed for the whole run. A kernel that reads per-person records then keeps contacts drawn before a record changed, without any warning if `projections` is left out too; with `projections`, the simulation stops with an error when a record the kernel reads changes without being declared.

## A route that finds its own contacts

A route can sample its own contacts instead of listing every candidate first. Listing them makes the cost grow with the number of candidates (*O(candidates)*) instead of the number of contacts (*O(contacts)*): little for a household or a handful of named neighbours, much more for a spatial kernel over a large population or contact with everyone in an area. Mass action (`EpiBranch.MassAction`, behind [`HomogeneousProcess`](@ref) and [`MixingProcess`](@ref)) is the example in the package itself: rather than list every member as a candidate contact and discard most of them, it samples directly the pairs that do have one, by skipping ahead through each mixing group at the bound rate of the group.

A route of your own takes the same seam. Declare [`EpiBranch.proposes_own_contacts`](@ref) `true` for the type of value held by `reach` in your route, and give it:

- [`EpiBranch.propose_along`](@ref)`(route, infector_id, state, open_t, close_t, capped, traits)`, returning the `(target_id, time)` pairs `route` proposes from `infector_id`'s window, open at `open_t` and due to close at `close_t`. `capped` is set when the window has no natural close and `close_t` is the time limit of the run instead: propose only up to it, and remember enough, on `route` itself, for `pending_beyond` to answer afterwards. The race submits each pair itself, dropping a target already settled or the infector itself, so `route` need not check either. It scales nothing further: if the contacts of `route` should depend on `susceptibility` or `infectiousness`, read them from [`EpiBranch.realise!`](@ref)`(state, id)` rather than `individuals(state)[id]`, which holds a placeholder value of 1 for anyone a lazily populated model (`NetworkProcess`, `RoutedNetwork`) has not yet reached.
- [`EpiBranch.route_pair_kernel`](@ref)`(route, infector_id, target_id, state)`, the unscaled contact-interval kernel between one pair, asked only when a proposed contact is blocked by a competing risk and the race needs to draw the next one for that pair.
- [`EpiBranch.pending_beyond`](@ref)`(route, state, reinfects)`, if `propose_along` can ever set `capped`: whether members `route` left unsampled past the time limit might still be reachable, so the race reports a run cut off rather than claiming an extinction it cannot vouch for. The default, `false`, suits a route that always proposes everything it draws.

If `pending_beyond` for a route can return `true`, `simulate(model, state; max_time)` cannot continue it unless the route supports a resumed run. Redrawing the remaining contacts beyond the window cap is supported only for the built-in mass-action route (`EpiBranch.MassAction`); any other such run stops with an error. A route of your own supports a resumed run only by wrapping a built-in route that does. The wrapper hands [`EpiBranch.resumable_route`](@ref)`(route)` and [`EpiBranch.resume_route!`](@ref)`(route, race, ri, old_max_time, traits, proposer)` to the route it wraps, passing `race` on unread and itself as `proposer` so that the redrawn contacts still go through it.


On `RoutedNetwork`, a route built this way has `kernel = nothing` because the route times its own contacts. See its docstring for the `n` keyword, needed once no `reach` is an adjacency list to read the node count from.

## Calendar schedules of your own

The `calendar` of a [`PairKernel`](@ref) multiplies its contact rate by a function of calendar time, for seasonal forcing or a contact rate that changes during an outbreak. The package provides two schedules: [`Steps`](@ref), which is piecewise constant, and [`Seasonal`](@ref), which is smooth. A plain callable `t -> multiplier` works too, and is read as smooth. Any other schedule is a type with a [`calendar_multiplier`](@ref EpiBranch.calendar_multiplier) method returning the (non-negative) multiplier at a calendar time, and [`calendar_shape`](@ref EpiBranch.calendar_shape) gives the kind of schedule:

- **Piecewise constant**, the default: also define [`next_calendar_break`](@ref EpiBranch.next_calendar_break), the first time strictly after `t` at which the multiplier changes (`Inf` if none). The cumulative rate is then summed exactly, one constant stretch at a time.
- **Smooth**: declare `EpiBranch.calendar_shape(::YourSchedule) = EpiBranch.SmoothCalendar()`, and the cumulative rate is integrated numerically.

A schedule of your own is for a shape neither built-in one gives. This one has two peaks a year:

```@example routes
struct TwoPeakSeasonal{T <: Real}
    amplitude::T
    first_peak::Float64
end
function EpiBranch.calendar_multiplier(s::TwoPeakSeasonal, t)
    return 1 + s.amplitude * cos(4π * (t - s.first_peak) / 365)
end
EpiBranch.calendar_shape(::TwoPeakSeasonal) = EpiBranch.SmoothCalendar()

kernel = PairKernel(context -> Exponential(4.0); calendar = TwoPeakSeasonal(0.5, 15.0))
seasonal_model = ModelSpec(NetworkProcess(community_adjacency, kernel);
    progression = [Transition(:recovered; from = :infection, delay = 8.0, terminal = true)])
simulate(seasonal_model; n_initial = 2, rng = StableRNG(1)).cumulative_cases
```

Simulation and the likelihood read a schedule only through these methods, so both use the same rate. Give the fields of the schedule a type parameter, as `TwoPeakSeasonal{T}` does for its amplitude, so the likelihood can be differentiated with respect to them. A worked seasonal example is in [Covariates and time-varying transmission](covariate-transmission.md).
