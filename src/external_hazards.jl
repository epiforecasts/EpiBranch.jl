# ── The community hazard ─────────────────────────────────────────────
#
# A model with a contact structure can also introduce cases from outside it: a
# non-negative rate (a constant hazard), a continuous distribution on the
# non-negative reals (a calendar-time hazard), or a piecewise-constant calendar
# schedule such as `Steps` giving the daily rate directly, for a community
# hazard that changes on known days. Any of these is shared by everyone, or
# differs between people, given as a vector with one entry per person or as a
# function of the person's number returning their own rate, distribution or
# schedule. Its simulators and this likelihood share these helpers and agree
# on when the term applies and what it is for each person.

# A calendar schedule is the hazard itself, not a multiplier on some other
# kernel. Only one the package integrates exactly, like `Steps`, is accepted:
# its `calendar_shape` must be `PiecewiseConstantCalendar`, which also rules
# out a plain function (read instead as one rate or distribution per person)
# and a `Real` or `AbstractVector` (neither defines `calendar_multiplier`).
_is_calendar_external(source) = hasmethod(calendar_multiplier, Tuple{typeof(source), Float64}) &&
    calendar_shape(source) isa PiecewiseConstantCalendar

# The daily rate a calendar schedule gives, as a survival distribution: a unit
# hazard (`Exponential(1.0)`) scaled by the schedule from calendar day 0. Its
# cumulative hazard at τ is the schedule integrated over `[0, τ]`.
_calendar_external_survival(source) = _CalendarScaledKernel(Exponential(1.0), source, 0.0)

# A distribution with negative support is rejected, because introductions cannot
# happen before time 0. A function's values are checked as they are read, but
# also eagerly at construction (`_check_external`), as a vector's are.
_valid_external(α::Real) = α >= 0
_valid_external(d::ContinuousUnivariateDistribution) = minimum(d) >= 0
_valid_external(v::AbstractVector) = all(_is_person_external, v)
_valid_external(::Function) = true
_valid_external(source) = _is_calendar_external(source)
_normalise_external(α::Real) = float(α)
_normalise_external(d::ContinuousUnivariateDistribution) = d
_normalise_external(v::AbstractVector) = map(_normalise_external, v)
_normalise_external(f::Function) = f
_normalise_external(source) = source

_external_time_type(α::Real) = typeof(float(α))
_external_time_type(d::Distribution) = _kernel_time_type(d)
_external_time_type(v::AbstractVector) = mapreduce(_external_time_type, promote_type, v; init = Float64)
_external_time_type(::Steps{T}) where {T} = T
_external_time_type(f::Function) = _takes_person(f) ? Float64 : _external_time_type(f(1))
_external_time_type(::Any) = Float64

# One person's own external hazard: a rate, a distribution, or a calendar
# schedule, read through `calendar_multiplier`/`next_calendar_break` rather
# than a check for `Steps`, so a user-defined piecewise-constant schedule
# works here too, inside a vector or returned from a function.
_is_person_external(s) = (s isa Real || s isa ContinuousUnivariateDistribution) &&
    _valid_external(s) || _is_calendar_external(s)

# Throws unless person `j`'s own hazard `s` is a valid one, giving the same
# message for a vector element and a function's return value alike.
function _check_person_external(s, j)
    _is_person_external(s) || throw(
        ArgumentError(
            "external_hazard($j) must return a non-negative number, a " *
                "continuous distribution, or a piecewise-constant calendar " *
                "schedule such as `Steps`, got $s"
        )
    )
    return s
end

# Throws unless `source` is a valid external hazard for a population of `n`.
# A function is checked for every person here, as a vector's elements already
# are by `_valid_external`.
function _check_external(source, n::Integer)
    _valid_external(source) || throw(
        ArgumentError(
            "external_hazard must be a non-negative number, a continuous " *
                "distribution, a piecewise-constant calendar schedule such as " *
                "`Steps`, a vector of any of those with one per person, or a " *
                "function of the person's number returning one of them"
        )
    )
    source isa AbstractVector && length(source) != n && throw(
        DimensionMismatch(
            "external_hazard has $(length(source)) entries for $n people"
        )
    )
    if source isa Function && !_takes_person(source)
        for j in 1:n
            _check_person_external(source(j), j)
        end
    end
    return nothing
end

"""
    community_hazard_active(source) -> Bool

Whether the community hazard `source` is in force. A zero rate is not; a
distribution is always on. A per-person vector is on when anyone's is, and a
function or a calendar schedule is taken to be on. Define a method for a new
kind of hazard source.
"""
community_hazard_active(α::Real) = α > 0
community_hazard_active(::ContinuousUnivariateDistribution) = true
community_hazard_active(v::AbstractVector) = any(community_hazard_active, v)
community_hazard_active(::Function) = true
community_hazard_active(source) = true

# Whether a source can stand as the explanation for an index case, with
# nobody infectious yet to draw on: true for every built-in source (a rate, a
# distribution and a calendar schedule alike are in force from time 0), so
# `compile_contact_pairs` explains index cases exactly when the hazard is
# active. A source read off the outbreak's own infectious windows, such as
# `MassActionHazard`, has nothing infectious before the first case and
# overrides this to `false`, leaving index cases conditioned on as without an
# external hazard.
_ext_explains_index(source) = true

# The community hazard as a calendar-time survival distribution: a constant rate
# α is `Exponential(1/α)` (hazard α, cumulative α·t); a distribution is itself;
# a calendar schedule is its daily rate integrated from day 0.
_ext_survival(α::Real) = Exponential(1 / α)
_ext_survival(d::ContinuousUnivariateDistribution) = d
_ext_survival(source) = _calendar_external_survival(source)

"""
    community_introduction_law(source, j)

Person `j`'s introduction-time distribution under the community hazard
`source`, or `nothing` when they face none. A calendar schedule is the same for
everyone, like a shared distribution. Define a method for a new kind of hazard
source.
"""
community_introduction_law(::Nothing, j) = nothing
community_introduction_law(d::ContinuousUnivariateDistribution, j) = d
community_introduction_law(α::Real, j) = community_hazard_active(α) ? _ext_survival(α) : nothing
community_introduction_law(v::AbstractVector, j) = community_introduction_law(v[j], j)
function community_introduction_law(f::Function, j)
    _takes_person(f) && throw(
        ArgumentError(
            "a rate that reads the person needs the data's recorded state"
        )
    )
    s = _check_person_external(f(j), j)
    return community_introduction_law(s, j)
end
community_introduction_law(source, j) = _calendar_external_survival(source)

_takes_person(f::Function) = hasmethod(f, Tuple{Int, Any})

"""
    community_introduction_law(source, j, person)

The law of person `j`, built as `person`. A rate function `(j, person) -> rate`
reads the attributes of the person here; every other source gives
`community_introduction_law(source, j)`.
"""
community_introduction_law(source, j, person) = community_introduction_law(source, j)
community_introduction_law(v::AbstractVector, j, person) =
    community_introduction_law(v[j], j, person)
function community_introduction_law(f::Function, j, person)
    _takes_person(f) || return community_introduction_law(f, j)
    s = _check_person_external(f(j, person), j)
    return community_introduction_law(s, j)
end

"""
    prepare_community_hazard(source)
    prepare_community_hazard(source, data)

The community hazard `source` with each rate turned into its introduction-time
distribution once, for the passes that read it person by person. The second
form also receives the `InfectionLayer` `data`, which a source read off the
infection record, such as [`MassActionHazard`](@ref), uses; every other source
ignores it. Define a method for a new kind of hazard source.
"""
prepare_community_hazard(α::Real) = community_introduction_law(α, 0)
prepare_community_hazard(d::ContinuousUnivariateDistribution) = d
prepare_community_hazard(v::AbstractVector) = map(s -> community_introduction_law(s, 0), v)
prepare_community_hazard(f::Function) = f
prepare_community_hazard(source) = _calendar_external_survival(source)

# Binds a `(j, person) -> rate` to the recorded `host_times` columns.
struct _RecordedPersonRate{F, H <: NamedTuple}
    rate::F
    columns::H
end
function community_introduction_law(r::_RecordedPersonRate, j)
    person = (; id = j, state = map(column -> column[j], r.columns))
    return community_introduction_law(r.rate, j, person)
end
function prepare_community_hazard(f::Function, data)
    _takes_person(f) || return f
    return _RecordedPersonRate(f, host_times(data))
end

prepare_community_hazard(source, data) = prepare_community_hazard(source)

# The parameter type of the community hazard over the `n` people, so that AD
# values in a fitted rate survive the reduction.
_ext_partype(d::ContinuousUnivariateDistribution, n) = Distributions.partype(d)
function _ext_partype(source, hosts)
    T = Union{}
    for j in (hosts isa Integer ? (1:hosts) : hosts)
        d = community_introduction_law(source, j)
        d === nothing || (T = promote_type(T, Distributions.partype(d)))
    end
    return T
end

# A community introduction time drawn under the hazard person `j` faces, or
# `Inf` when they face none.
function _ext_draw(rng::AbstractRNG, source, j::Integer, susceptibility)
    d = community_introduction_law(source, j)
    d === nothing && return oftype(float(susceptibility), Inf)
    return _traits_scaled_draw(rng, d, susceptibility)
end
function _ext_draw(rng::AbstractRNG, source, j::Integer, person::Individual)
    d = community_introduction_law(source, j, person)
    d === nothing && return oftype(float(person.susceptibility), Inf)
    return _traits_scaled_draw(rng, d, person.susceptibility)
end

# ── Mass action as an external hazard ────────────────────────────────
#
# Mass action gives every susceptible the same hazard, the force of infection
# β·I(t)/N, with I(t) the number of people the infection layer records as
# infectious at calendar time t. That count comes straight from the layer's own
# (known or augmented) infectious and removal times, so there is no ODE and no
# mean-field approximation: it is the same exact count the pairwise sources
# already read those times for. The count changes only where someone's window
# opens or closes, so it is a piecewise-constant calendar hazard, built once per
# evaluation and read through the same seam as a `Steps` schedule.

"""
    MassActionHazard(; transmission_rate, population = NoPopulation())

A frequency-dependent hazard for [`pairwise_surv_loglik`](@ref)'s
`external_hazard`: the mass-action force of infection, `transmission_rate *
I(t) / N`, for `N` the size of the [`Population`](@ref), where `I(t)` is the number of people the data's
[`InfectionLayer`](@ref) records as infectious at calendar time `t`. It is
read exactly off the layer's own `infectious_time` and `removal_time`, known or
augmented, with no ODE and no further approximation.

Pass it alone, for an outbreak with no structure beyond its size, or beside a
household or network contact structure, for mass action from the wider
community on top of exposure within it. The `population` is the mixing
population mass action spreads through, `Population(n)` or `population_size = n`
for short, which a traced household or network may be a part of, so `n` need
not match the number of people the data covers. Without one it is the people in
the data, which is the whole mixing population when every household is
included, and the sum of the household sizes is smaller than it when the
households are a sample.

`I(t)` counts only the people in the layer. When the layer is a sample of the
mixing population, infectious people outside it are missing from `I(t)`. The
community force of infection is then underestimated and `transmission_rate`
absorbs the difference. `transmission_rate` is therefore identified only when
the layer covers every infectious person in the mixing population. Beside a
household or network structure, the infectious household members of a
susceptible are counted in `I(t)` as well as in their own pairwise rows, as in
[`HomogeneousProcess`](@ref) with households. Keep this in mind when
interpreting `transmission_rate`.

For a sample, give the community force of infection directly as the
`external_hazard` instead of using `MassActionHazard`. It is a `Steps` schedule
over calendar time, for instance from surveillance incidence.

A person is counted in `I(t)` over `[infectious_time, removal_time)`, the
half-open window the simulator uses, as in a pairwise row. A secondary infected at the exact
moment their infector is removed is therefore not explained by that infector, but one infected at the
moment their infector becomes infectious is. Nobody is counted in their own `I(t)`.

With nobody infectious before the first case, mass action alone cannot explain
an index case: [`pairwise_surv_loglik`](@ref) conditions on index cases under
a `MassActionHazard` exactly as it does with no external hazard at all, even
though the hazard is otherwise in force for everybody else.

`transmission_rate` may be an automatic-differentiation value, as for
[`HomogeneousProcess`](@ref)'s field of the same name, so the likelihood stays
differentiable in it. Interventions enter as for any other source: one that
only starts or ends infectious windows is already reflected in `I(t)`, and one
that changes a person's own susceptibility, such as vaccination, reaches it
through [`susceptibility_components`](@ref EpiBranch.susceptibility_components)
like every other hazard they face.

This is a likelihood-only hazard: unlike a constant rate or a `Steps` schedule,
it cannot be passed as a process's own `external_hazard` to simulate from,
because it is read off an outbreak that already exists.

# Example

Mass action from a community of 800 on top of exposure within traced
households of 4:

```julia
using EpiBranch, Distributions, StableRNGs
truth = ModelSpec(
    HouseholdProcess(fill(4, 200), Exponential(4.0));
    progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)]
)
data = household_infections(simulate(truth; rng = StableRNG(3)), truth)
mass_action = MassActionHazard(; transmission_rate = 0.05, population = Population(800))
pairwise_surv_loglik(Exponential(4.0), data; external_hazard = mass_action)
```
"""
struct MassActionHazard{T <: Real}
    transmission_rate::T
    population::Union{NoPopulation, SinglePopulation}
end

function MassActionHazard(;
        transmission_rate, population = NoPopulation(), population_size = NoPopulation()
    )
    pop = _reject_immune(_population_input(population, population_size), "MassActionHazard")
    pop isa GroupedPopulation && throw(
        ArgumentError(
            "MassActionHazard mixes one population, so give `Population(n)`, not sizes by group"
        )
    )
    (isfinite(transmission_rate) && transmission_rate >= 0) || throw(
        ArgumentError("transmission_rate must be a finite, non-negative number (β ≥ 0)")
    )
    return MassActionHazard(float(transmission_rate), pop)
end

# The size of the population mass action spreads through: the one given, or the
# people in the data.
_mass_action_size(::NoPopulation, n_people::Integer) = max(Int(n_people), 1)
_mass_action_size(p::SinglePopulation, ::Integer) = p.size

_valid_external(::MassActionHazard) = true
community_hazard_active(m::MassActionHazard) = m.transmission_rate > 0
# Nobody is infectious before the first case, so mass action alone cannot
# explain one; the likelihood conditions on index cases under it instead.
_ext_explains_index(::MassActionHazard) = false

# A process's own `external_hazard` prepares without an outbreak to read, so a
# `MassActionHazard` given there (rather than to `pairwise_surv_loglik`) is
# caught here, before simulation reaches for a schedule it cannot build.
function prepare_community_hazard(::MassActionHazard)
    throw(
        ArgumentError(
            "MassActionHazard is read off an outbreak's own infection record and " *
                "cannot be simulated from; pass it as the `external_hazard` of " *
                "`pairwise_surv_loglik`, not of a process"
        )
    )
end

_refuse_mass_action(::Any, _) = nothing
function _refuse_mass_action(::MassActionHazard, what)
    throw(
        ArgumentError(
            "MassActionHazard counts the infectious from infectious and removal " *
                "times only, so it cannot represent $what. Use a pairwise kernel " *
                "with the same rate, `Exponential(population_size / transmission_rate)`, " *
                "as `loglikelihood` does for a `HomogeneousProcess`"
        )
    )
end

# The number infectious at calendar time t, population-wide, as a
# piecewise-constant step function: `counts[1]` (always 0, nobody infectious
# before the first window opens) up to `breaks[1]`, `counts[k + 1]` from
# `breaks[k]` on. It is its own survival distribution, with its own
# `cumhazard`, `hazard` and `loghazard` below, rather than a multiplier read
# through a `Steps`-style calendar schedule, because the two kinds of query
# need different conventions at a boundary (see `_mass_action_count`), and a
# shared schedule type cannot give both. `mass_action_schedule` builds one
# from a population's own windows; a companion package builds one from a
# single named route's.
struct _MassActionSchedule{Tt <: Real, Tv <: Real}
    β::Tv
    N::Int
    breaks::Vector{Tt}
    counts::Vector{Int}
    opens::Vector{Tt}
    closes::Vector{Tt}
    own_open::Vector{Tt}
    own_close::Vector{Tt}
    self::Int
end

# A person counts over `[open, close)`, the simulator's half-open window: a
# window opening at `t` is counted at `t`, and one closing at `t` is already
# gone. The person `self` faces the hazard from everybody else, so their own
# window, which opens no earlier than their own infection, is left out. A
# lookup in `breaks` would merge an opening and a closing at the same time,
# so it cannot be used here.
function _mass_action_count(s::_MassActionSchedule, t::Real)
    n = searchsortedlast(s.opens, t) - searchsortedlast(s.closes, t)
    if s.self > 0 && s.own_open[s.self] <= t < s.own_close[s.self]
        n -= 1
    end
    return n
end

_mass_action_rate(s::_MassActionSchedule, t::Real) = s.β * _mass_action_count(s, t) / s.N

SurvivalDistributions.hazard(s::_MassActionSchedule, t::Real) = _mass_action_rate(s, t)

function SurvivalDistributions.loghazard(s::_MassActionSchedule, t::Real)
    rate = _mass_action_rate(s, t)
    rate > 0 || return oftype(float(rate), -Inf)
    return log(rate)
end

# The step function's own area, summed segment by segment: an integral does
# not see which side of a boundary `_mass_action_count` counts as closed, so
# this is exact regardless of that convention.
function SurvivalDistributions.cumhazard(s::_MassActionSchedule, τ::Real)
    total = zero(float(τ))
    lo = zero(τ)
    for idx in eachindex(s.breaks)
        hi = min(s.breaks[idx], τ)
        if hi > lo
            total += s.counts[idx] * (hi - lo)
            lo = hi
        end
        lo < τ || break
    end
    # When nobody is left infectious the tail adds nothing, even for an
    # unbounded τ, where `0 * Inf` would give NaN.
    lo < τ && s.counts[end] > 0 && (total += s.counts[end] * (τ - lo))
    return total * s.β / s.N
end

Base.maximum(::_MassActionSchedule) = Inf
Distributions.partype(s::_MassActionSchedule{Tt, Tv}) where {Tt, Tv} = promote_type(Tt, Tv)

"""
    mass_action_schedule(m, infectious_time, removal_time)

The mass-action hazard schedule for a population: every window opening or
closing, over whichever hosts and windows the caller gives (the infectious
windows of the whole population for a plain `InfectionLayer`, or those of one
route for a routed one), folded into the running count between them. An open
window with no recorded close (still infectious at the end of the data) never
closes the count back down.
"""
function mass_action_schedule(
        m::MassActionHazard, infectious_time::AbstractVector{<:Real},
        removal_time::AbstractVector{<:Real}
    )
    Tt = promote_type(eltype(infectious_time), eltype(removal_time), Float64)
    events = Tuple{Tt, Int}[]
    for i in eachindex(infectious_time)
        isfinite(infectious_time[i]) || continue
        push!(events, (Tt(infectious_time[i]), 1))
        isfinite(removal_time[i]) && push!(events, (Tt(removal_time[i]), -1))
    end
    sort!(events; by = first)
    opens = Tt[e[1] for e in events if e[2] == 1]
    closes = Tt[e[1] for e in events if e[2] == -1]

    breaks = Tt[]
    counts = Int[0]
    count = 0
    k = 1
    while k <= length(events)
        t = events[k][1]
        while k <= length(events) && events[k][1] == t
            count += events[k][2]
            k += 1
        end
        push!(breaks, t)
        push!(counts, count)
    end
    Tv = promote_type(typeof(m.transmission_rate), Float64)
    N = _mass_action_size(m.population, length(infectious_time))
    own_open = Tt[isfinite(t) ? Tt(t) : Tt(Inf) for t in infectious_time]
    own_close = Tt[Tt(t) for t in removal_time]
    return _MassActionSchedule(
        Tv(m.transmission_rate), N, breaks, counts, opens, closes, own_open, own_close, 0
    )
end

function prepare_community_hazard(m::MassActionHazard, data::InfectionLayer)
    _schedule_is_exact(data, nothing) ||
        _refuse_mass_action(m, "an isolation that ends or leaks")
    return mass_action_schedule(m, data.infectious_time, data.removal_time)
end

# Every person shares the one population-wide schedule, except that their own
# window is left out of their own `I(t)`.
function community_introduction_law(s::_MassActionSchedule, j)
    j isa Integer && 1 <= j <= length(s.own_open) || return s
    return _MassActionSchedule(
        s.β, s.N, s.breaks, s.counts, s.opens, s.closes, s.own_open, s.own_close, j
    )
end
_ext_partype(s::_MassActionSchedule, n) = Distributions.partype(s)

# ── A sum of external sources ────────────────────────────────────────

"""
    SumHazard(sources...)
    source1 + source2

The external hazard that is the sum of several sources, for
the `external_hazard` argument of [`pairwise_surv_loglik`](@ref): each person faces the
hazards of all the sources at once, and an infection is attributed to
whichever source infects first. Each source is anything `external_hazard` accepts on its own: a
rate, a distribution, a calendar schedule such as `Steps`, a per-person vector
or function of those, or a [`MassActionHazard`](@ref). `+` builds one when
either side is a [`MassActionHazard`](@ref) or a `SumHazard`.

The sum explains an index case whenever at least one active source does. A
constant or calendar importation hazard explains one from time 0, but mass
action alone does not. Mass action plus an importation rate therefore treats
index cases as importations instead of conditioning on them.

Like [`MassActionHazard`](@ref), a sum is likelihood-only: it cannot be passed
as the `external_hazard` of a process to simulate from.

# Example

Mass action from a community of 800 plus a constant importation rate:

```julia
mass_action = MassActionHazard(; transmission_rate = 0.05, population = Population(800))
pairwise_surv_loglik(Exponential(4.0), data;
    external_hazard = mass_action + 0.002)
```
"""
struct SumHazard{S <: Tuple}
    sources::S
end
SumHazard(sources...) = SumHazard(sources)
_refuse_mass_action(s::SumHazard, what) = foreach(p -> _refuse_mass_action(p, what), s.sources)

Base.:+(a::MassActionHazard, b::MassActionHazard) = SumHazard(a, b)
Base.:+(a::MassActionHazard, b::SumHazard) = SumHazard(a, b.sources...)
Base.:+(a::SumHazard, b::MassActionHazard) = SumHazard(a.sources..., b)
Base.:+(a::SumHazard, b::SumHazard) = SumHazard(a.sources..., b.sources...)
Base.:+(a::MassActionHazard, b) = SumHazard(a, b)
Base.:+(a, b::MassActionHazard) = SumHazard(a, b)
Base.:+(a::SumHazard, b) = SumHazard(a.sources..., b)
Base.:+(a, b::SumHazard) = SumHazard(a, b.sources...)

_valid_external(s::SumHazard) = !isempty(s.sources) && all(_valid_external, s.sources)
community_hazard_active(s::SumHazard) = any(community_hazard_active, s.sources)
# An inactive part (a zero rate) explains nothing, so only active parts count.
function _ext_explains_index(s::SumHazard)
    return any(p -> community_hazard_active(p) && _ext_explains_index(p), s.sources)
end

function _check_external(s::SumHazard, n::Integer)
    _valid_external(s) || throw(
        ArgumentError(
            "a SumHazard needs at least one source, each a valid external hazard"
        )
    )
    for p in s.sources
        _check_external(p, n)
    end
    return nothing
end

function prepare_community_hazard(::SumHazard)
    throw(
        ArgumentError(
            "a SumHazard is read for the likelihood only and cannot be " *
                "simulated from; pass it as the `external_hazard` of " *
                "`pairwise_surv_loglik`, not of a process"
        )
    )
end

# The sources prepared once, each against the data it may read.
struct _PreparedSum{S <: Tuple}
    sources::S
end
prepare_community_hazard(s::SumHazard, data) = _PreparedSum(map(p -> prepare_community_hazard(p, data), s.sources))

# One person's summed survival distribution: the hazards of their active parts
# add, and so do their cumulative hazards.
struct _SumSurvival{S <: Tuple}
    parts::S
end

function community_introduction_law(s::_PreparedSum, j, person = nothing)
    parts = Tuple(
        filter(
            !isnothing,
            [person === nothing ? community_introduction_law(p, j) : community_introduction_law(p, j, person) for p in s.sources]
        )
    )
    isempty(parts) && return nothing
    length(parts) == 1 && return only(parts)
    return _SumSurvival(parts)
end

function SurvivalDistributions.cumhazard(s::_SumSurvival, τ::Real)
    return sum(p -> cumhazard(p, τ), s.parts)
end
function SurvivalDistributions.hazard(s::_SumSurvival, t::Real)
    return sum(p -> hazard(p, t), s.parts)
end
function SurvivalDistributions.loghazard(s::_SumSurvival, t::Real)
    h = hazard(s, t)
    h > 0 || return oftype(float(h), -Inf)
    return log(h)
end
Base.maximum(s::_SumSurvival) = minimum(maximum, s.parts)
function Distributions.partype(s::_SumSurvival)
    return promote_type(map(Distributions.partype, s.parts)...)
end
