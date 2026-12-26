# ── Infections from outside ──────────────────────────────────────────
#
# Two ways a run is fed from outside its own transmission, as values that every
# model takes as `introductions`. Each model reads the forms that apply to it.

"""
    IntroducedCases(; times = nothing, rate = nothing, until = Inf)

Cases that arrive from outside, at times that do not depend on how many
susceptibles remain. An arrival is dropped if nobody is left for it to infect; in
a [`BranchingProcess`](@ref) with a finite `population`, that is once the group
of the arrival has no susceptibles left. Pass it as the `introductions` of a model. Give either

- `times`, a vector of the days on which a case arrives, or
- `rate`, the arrivals per day: a number, a [`Steps`](@ref) schedule giving the
  rate on each day, or a function of the day returning it. A [`Seasonal`](@ref)
  has no scale and gives about one arrival a day; to scale it, use a function,
  `t -> 5 * EpiBranch.calendar_multiplier(Seasonal(...), t)`. A function of the
  day is bounded by its largest value on a 1001-point grid over the run, and a
  peak narrower than the grid spacing can be missed; an arrival on a day when
  the rate exceeds that bound raises an `ArgumentError`.

A `rate` draws the arrivals as a Poisson process over the run, which needs a
finite end: `max_time` or `until`. `until` is the last day an arrival can
happen; later `times` are dropped.

A run paused with arrivals still due is not extinct. Continuing it draws the arrivals up to the new `max_time`.

Arrivals come in addition to the index cases at time 0 and are recorded with
`:infection_route = :arrival`, whereas cases from an
[`IntroductionHazard`](@ref) are recorded as `:external`. In a [`BranchingProcess`](@ref) the
type of each arrival is drawn uniformly from the types. In a model of a fixed population each
arrival infects a host chosen at random from those not yet infected on its day,
never one that contact has infected earlier.

```julia
IntroducedCases(times = [7.0, 21.0])
IntroducedCases(rate = Steps([30.0], [0.2, 0.05]), until = 90.0)
```
"""
struct IntroducedCases{R}
    times::Union{Nothing, Vector{Float64}}
    rate::R
    until::Float64
end

function IntroducedCases(; times = nothing, rate = nothing, until = Inf)
    (times === nothing) == (rate === nothing) && throw(
        ArgumentError("IntroducedCases takes either `times` or `rate`, not both or neither")
    )
    end_ = _check_community_end(until)
    if times !== nothing
        times isa AbstractVector{<:Real} && all(t -> isfinite(t) && t >= 0, times) || throw(
            ArgumentError("IntroducedCases `times` must be a vector of finite, non-negative days")
        )
        return IntroducedCases{Nothing}(Float64.(times), nothing, end_)
    end
    return IntroducedCases(nothing, _check_arrival_rate(rate), end_)
end

_check_arrival_rate(rate::Real) = isfinite(rate) && rate >= 0 ? Float64(rate) :
    throw(ArgumentError("an IntroducedCases `rate` must be finite and non-negative"))
function _check_arrival_rate(schedule)
    hasmethod(calendar_multiplier, Tuple{typeof(schedule), Float64}) || throw(
        ArgumentError(
            "an IntroducedCases `rate` must be a number, a `Steps` schedule or a " *
                "function of the day, got $(typeof(schedule))"
        )
    )
    return schedule
end

"""
    IntroductionHazard(; rate, until = Inf)

The daily hazard of infection from outside for each susceptible, as the
community force of infection on a model of a fixed population. Pass it as the
`introductions` of a [`HomogeneousProcess`](@ref), [`MixingProcess`](@ref),
[`NetworkProcess`](@ref), [`HouseholdProcess`](@ref) or [`RoutedNetwork`](@ref).
A [`BranchingProcess`](@ref) has no susceptibles to expose and refuses it.

`rate` is a constant rate per person per day, a continuous distribution of the
time (in days) at which each person would be infected from outside, or a
piecewise-constant calendar schedule such as [`Steps`](@ref) giving the daily
rate. To let it differ between people, give a vector with one rate,
distribution or schedule per person, or a function `j -> rate, distribution or
schedule` of person `j`'s number, or `(j, person) -> rate, distribution or
schedule` to read the attributes of the person (the [`Individual`](@ref)) a
simulation has built, such as their group. A likelihood reads them from the `host_times` of the record as `person.state`, e.g. `infections(state, model; host_times = (:group,))`, or from [`HouseholdFinalStatuses`](@ref).
Introductions happen only until day `until`,
which must be finite for a hazard that is in force: an unbounded window would
infect everyone.

Cases an introduction infects are recorded with `:infection_route = :external`.
When the hazard is in force, it replaces the `n_initial` index cases at time 0;
chosen `initial_cases` are infected at day 0 regardless.

```julia
IntroductionHazard(rate = 0.002, until = 60.0)
```
"""
struct IntroductionHazard{R}
    rate::R
    until::Float64
end

function IntroductionHazard(; rate, until = Inf)
    _valid_external(rate) || throw(
        ArgumentError(
            "an IntroductionHazard `rate` must be a non-negative number, a continuous " *
                "distribution, a piecewise-constant calendar schedule such as `Steps`, " *
                "a vector of any of those with one per person, or a function of the " *
                "person's number returning one of them"
        )
    )
    return IntroductionHazard(_normalise_external(rate), _check_community_end(until))
end

function Base.show(io::IO, c::IntroducedCases)
    arrivals = c.times === nothing ? "rate = $(c.rate)" : "times = $(c.times)"
    return print(io, "IntroducedCases(", arrivals, isfinite(c.until) ? ", until = $(c.until)" : "", ")")
end
function Base.show(io::IO, h::IntroductionHazard)
    return print(io, "IntroductionHazard(rate = ", h.rate, isfinite(h.until) ? ", until = $(h.until)" : "", ")")
end

const _Introduction = Union{IntroducedCases, IntroductionHazard}

# The introductions a model was given, as a tuple holding at most one of each
# kind.
_introduction_tuple(::Nothing) = ()
_introduction_tuple(x::_Introduction) = (x,)
function _introduction_tuple(x::Tuple)
    parts = Any[]
    for p in x
        append!(parts, _introduction_tuple(p))
    end
    count(p -> p isa IntroducedCases, parts) <= 1 &&
        count(p -> p isa IntroductionHazard, parts) <= 1 || throw(
        ArgumentError(
            "`introductions` takes at most one IntroducedCases and one IntroductionHazard"
        )
    )
    return Tuple(parts)
end
function _introduction_tuple(x)
    throw(
        ArgumentError(
            "`introductions` takes an IntroducedCases, an IntroductionHazard or a tuple " *
                "of both, not $(typeof(x)): a plain number could mean either"
        )
    )
end

"""
    validate_introductions(introductions, n) -> Tuple

What a fixed-population structure's constructor does with its `introductions`:
check that they are an [`IntroducedCases`](@ref), an [`IntroductionHazard`](@ref)
or a tuple of both, and that a hazard covers `n` people. Returns them as a tuple.
"""
function validate_introductions(introductions, n::Integer)
    parts = _introduction_tuple(introductions)
    for p in parts
        p isa IntroductionHazard && _check_external(p.rate, n)
    end
    return parts
end

# Without a population there is no size to check a per-person hazard against.
validate_introductions(introductions, ::NoPopulation) = _introduction_tuple(introductions)

"""
    introductions(model) -> Tuple

The [`IntroducedCases`](@ref) and [`IntroductionHazard`](@ref) a model was
built with, as a tuple. Empty when it has none.
"""
introductions(::TransmissionModel) = ()

function _find_introduction(::Type{T}, model) where {T}
    for p in introductions(model)
        p isa T && return p
    end
    return nothing
end

# The community hazard and the end of its window, in the form the seeding and
# likelihood helpers read: a zero rate and an infinite end when there is none.
function _hazard_rate(intros)
    for p in intros
        p isa IntroductionHazard && return p.rate
    end
    return 0.0
end
_external_hazard(model) = _hazard_rate(introductions(model))
function _community_end(model)
    h = _find_introduction(IntroductionHazard, model)
    return h === nothing ? Inf : h.until
end

# The hazard handed to `sellke_race!` as its `introduction`, or `nothing`.
function _race_introduction(model)
    hazard = _external_hazard(model)
    community_hazard_active(hazard) || return nothing
    return (prepare_community_hazard(hazard), _community_end(model))
end

# The days in `(from, max_time]` on which introduced cases arrive.
function _arrival_times(cases::IntroducedCases, from::Real, max_time::Real, rng)
    horizon = min(cases.until, Float64(max_time))
    cases.times === nothing && !isfinite(horizon) && throw(
        ArgumentError(
            "IntroducedCases at a rate need a finite time limit: pass `max_time` or `until`"
        )
    )
    cases.times === nothing || return filter(t -> from < t <= horizon, cases.times)
    rate = cases.rate
    start = max(Float64(from), 0.0)
    rate_at(t) = rate isa Real ? Float64(rate) : Float64(calendar_multiplier(rate, t))
    bound = rate isa Real ? Float64(rate) : calendar_bound(rate)
    bound === nothing && (bound = 1.1 * maximum(rate_at, range(start, horizon; length = 1001)))
    times = Float64[]
    bound > 0 || return times
    rng = stream(rng, :introduced_cases, :arrival_times)
    t = start + randexp(rng) / bound
    while t < horizon
        r = rate_at(t)
        r <= bound || throw(
            ArgumentError(
                "the IntroducedCases rate $r on day $t exceeds its bound $bound; " *
                    "a function of the day is bounded by its largest value on a grid " *
                    "over the run, so use a `Steps` schedule for a narrow peak"
            )
        )
        rand(rng) * bound <= r && push!(times, t)
        t += randexp(rng) / bound
    end
    return times
end

# Whether `cases` can still bring an arrival after `max_time`.
function _arrivals_due(cases::IntroducedCases, max_time::Real)
    cases.until > max_time || return false
    cases.times === nothing && return !(cases.rate isa Real) || cases.rate > 0
    return any(t -> max_time < t <= cases.until, cases.times)
end

function _import_times(model, opts::SimOpts, rng)
    cases = _find_introduction(IntroducedCases, model)
    cases === nothing && return ()
    return _arrival_times(
        cases, -Inf, Float64(minimum(time_bound, opts.stopping_rules; init = Inf)), rng
    )
end

"""
    introduction_arrivals(model, opts, rng)

The days on which `model`'s [`IntroducedCases`](@ref) arrive, to pass to
[`sellke_race!`](@ref EpiBranch.sellke_race!) as `arrivals`. Empty when it has
none.
"""
introduction_arrivals(model, opts::SimOpts, rng) = _import_times(model, opts, rng)

"""
    seed_observed_cases!(best, opts)

Add to the candidate infection-time table `best` of a fixed population the
hosts of `opts`' observed cases at their listed times. Call it after the index
cases and the community hazard have seeded `best`.
"""
function seed_observed_cases!(best, opts::SimOpts)
    if opts.initial_times !== nothing
        for (id, t) in zip(opts.initial_cases, opts.initial_times)
            best[id] = convert(eltype(best), t)
        end
    end
    return nothing
end

const _REMOVED_INTRODUCTION_KEYWORDS = (
    importations = "`introductions`: `IntroducedCases(times = ...)` for a vector of days, or `IntroducedCases(rate = ...)` for a rate",
    external_hazard = "`introductions = IntroductionHazard(rate = ..., until = ...)`",
    community_end = "the `until` of `IntroductionHazard`: `introductions = IntroductionHazard(rate = ..., until = ...)`",
)

# A branching process refuses an `IntroductionHazard`, having no susceptibles.
const _BRANCHING_INTRODUCTION_KEYWORDS = (
    importations = _REMOVED_INTRODUCTION_KEYWORDS.importations,
    external_hazard = "`introductions = IntroducedCases(rate = ..., until = ...)`",
    community_end = "the `until` of `IntroducedCases`: `introductions = IntroducedCases(rate = ..., until = ...)`",
)

function _reject_removed_keywords(model, kwargs)
    isempty(kwargs) && return nothing
    name = first(keys(kwargs))
    hints = model == "BranchingProcess" ? _BRANCHING_INTRODUCTION_KEYWORDS :
        _REMOVED_INTRODUCTION_KEYWORDS
    hint = get(hints, name, nothing)
    message = "$model has no keyword argument `$name`"
    throw(ArgumentError(hint === nothing ? message : "$message: use $hint."))
end
