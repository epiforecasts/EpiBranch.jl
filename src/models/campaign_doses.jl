# ── Vaccination campaigns read as doses ──────────────────────────────
#
# The count-level simulation and the population ledger of the individual race
# read a vaccination campaign as a number of doses. A `GroupVaccination`
# campaign gives its doses to the susceptibles of each type. A `MassVaccination`
# does the same for the population, so that those it protects leave the
# susceptibles. The doses of an interval come from the budget of a
# `CapacityConstrained` and the window of a `Scheduled` around it.

# ── The campaign read from a ModelSpec ───────────────────────────────

struct GroupDosing{E, C, D, I, W}
    group_key::Symbol
    leaky_efficacy::E
    coverage::C
    dose_delay::D
    delay_to_immunity::I
    waning::W
end

"""
    gives_group_doses(intervention) -> Bool

Whether `intervention` gives doses to groups, so that a model of counts can
apply it. The default is `false`. An intervention that opts in defines
`dose_group_key` and `dose_efficacy`, and may define the others:

  - `dose_group_key(iv) -> Symbol`: the attribute whose values are the groups.
  - `dose_efficacy(iv)`: the share of people reached that a dose protects, a
    number between 0 and 1. For a vaccination it is `all_or_nothing_efficacy * leaky_efficacy`.
  - `dose_coverage(iv)`: the share of a triggered group reached (default `1.0`).
  - `dose_delay(iv)`: the days from the trigger to the dose (default `0.0`).
  - `dose_delay_to_immunity(iv)`: the days from dose to protection (default `0`).
  - `dose_waning(iv)`: the waning of protection (default `nothing`).
"""
gives_group_doses(::AbstractIntervention) = false
gives_group_doses(::GroupVaccination) = true

"""
    dose_group_key(intervention) -> Symbol

For extension authors: the attribute whose values are the groups that
`intervention` gives doses to. No default; required when
[`gives_group_doses`](@ref EpiBranch.gives_group_doses) is `true`.
"""
function dose_group_key end

"""
    dose_efficacy(intervention)

For extension authors: the share of the people a dose of `intervention` reaches
that it protects, a number between 0 and 1. No default; required when
[`gives_group_doses`](@ref EpiBranch.gives_group_doses) is `true`.
"""
function dose_efficacy end

"""
    dose_coverage(intervention)

For extension authors: the share of a triggered group that `intervention`
reaches. Defaults to `1.0`.
"""
dose_coverage(::AbstractIntervention) = 1.0

"""
    dose_delay(intervention)

For extension authors: the days from the trigger to the dose. Defaults to `0.0`.
"""
dose_delay(::AbstractIntervention) = 0.0

"""
    dose_delay_to_immunity(intervention)

For extension authors: the days from a dose to protection. Defaults to `0`.
"""
dose_delay_to_immunity(::AbstractIntervention) = 0

"""
    dose_waning(intervention)

For extension authors: the waning of protection after a dose. Defaults to
`nothing`, no waning.
"""
dose_waning(::AbstractIntervention) = nothing

dose_group_key(gv::GroupVaccination) = gv.group_key
dose_efficacy(gv::GroupVaccination) = _protected_share(leaky_efficacy(gv), all_or_nothing_efficacy(gv))

# A count of people protected by a dose draws each recipient's leaky_efficacy once,
# so the share a dose protects is the share the vaccine protects times their leaky_efficacy.
# A leaky_efficacy that is not a number is left for the engine to refuse.
_protected_share(p::Real, r) = p * r
_protected_share(p, r) = p
dose_coverage(gv::GroupVaccination) = gv.coverage
dose_delay(gv::GroupVaccination) = gv.dose_delay
dose_delay_to_immunity(gv::GroupVaccination) = delay_to_immunity(gv)
dose_waning(gv::GroupVaccination) = leaky_waning(gv)

function _group_dosing(iv::AbstractIntervention)
    gives_group_doses(iv) || return nothing
    return GroupDosing(
        dose_group_key(iv), dose_efficacy(iv), dose_coverage(iv),
        dose_delay(iv), dose_delay_to_immunity(iv), dose_waning(iv)
    )
end

# What every engine that reads a campaign rather than simulating individuals
# can apply, in the wording of its refusals.
const _CAMPAIGN_SUPPORT = "a GroupVaccination, alone or under Scheduled (a " *
    "start_time, end_time and start_after_cases or Infections trigger only) and " *
    "CapacityConstrained (one per campaign, " *
    "with a shared or `PerGroup` budget and `on_refusal = DropRefused()`)"

function _refuse_campaign(engine, what, reason = "")
    throw(
        ArgumentError(
            "$engine cannot apply $what$reason: it reads only $_CAMPAIGN_SUPPORT. " *
                "To run this intervention, use `simulate` on a model of individuals"
        )
    )
end

# Peel `Scheduled` and `CapacityConstrained` wrappers off an intervention,
# keeping what each says about when and how many doses are given.
function _unwrap_campaign(iv, window, budget, engine, after = 0)
    if iv isa Scheduled
        w = _clock_window(iv, engine)
        return _unwrap_campaign(
            iv.intervention, (max(window[1], w.start), min(window[2], w.stop)), budget,
            engine, max(after, w.after)
        )
    elseif iv isa CapacityConstrained
        budget === nothing || _refuse_campaign(
            engine, "a campaign with more than one CapacityConstrained"
        )
        iv.on_refusal isa DropRefused || _refuse_campaign(
            engine, "`on_refusal = $(nameof(typeof(iv.on_refusal)))`",
            " (each person is offered a dose once)"
        )
        return _unwrap_campaign(iv.intervention, window, iv, engine, after)
    end
    return iv, window, budget, after
end

_clock_window(s::Scheduled, engine) = _clock_window(s.window, engine)
_clock_window(window::ClockWindow, engine) = window
function _clock_window(::Nothing, engine)
    return _refuse_campaign(
        engine, "a Scheduled gated on a trigger or predicate other than a count of infections",
        " (there is no window to read)"
    )
end

# A vaccination campaign the count-level simulation can apply. `dosing` is
# `nothing` for one dosing contacts. `after` is the number of infections that
# must occur before the window opens.
struct _Campaign{B, D}
    leaky_efficacy::Float64
    window::Tuple{Float64, Float64}
    budget::B
    dosing::D
    after::Int
    coverage::Float64
end

_count_dosing(leaf) = _group_dosing(leaf)
function _count_dosing(mv::MassVaccination)
    return GroupDosing(
        :type, _protected_share(leaky_efficacy(mv), all_or_nothing_efficacy(mv)), mv.coverage, 0.0,
        delay_to_immunity(mv), leaky_waning(mv)
    )
end
_dosing_rule(leaf) = nothing
_dosing_rule(mv::MassVaccination) = mv.dosing

# Reads the wrappers around an intervention, then its dose traits. Anything
# else, or a `Scheduled` with a condition other than a calendar window, cannot be
# applied to a count and is named in the error.
function _campaign(iv::AbstractIntervention, window, budget; engine = "the count-level simulation")
    leaf, window, budget, after = _unwrap_campaign(iv, window, budget, engine)
    dosing = _count_dosing(leaf)
    dosing === nothing && _refuse_campaign(engine, nameof(typeof(leaf)))
    name = nameof(typeof(leaf))
    budget === nothing && throw(
        ArgumentError(
            "$engine needs $name wrapped in CapacityConstrained: " *
                "without a dose budget there is no number of doses to give"
        )
    )
    dosing.group_key === :type || throw(
        ArgumentError(
            "$engine applies $name to the types, so it needs " *
                "group_key = :type, not :$(dosing.group_key)"
        )
    )
    dosing.leaky_efficacy isa Real || throw(
        ArgumentError(
            "$engine needs a numeric leaky_efficacy for $name, " *
                "not $(typeof(dosing.leaky_efficacy))"
        )
    )
    dosing.coverage isa Real && 0 <= dosing.coverage <= 1 || throw(
        ArgumentError(
            "$engine needs a coverage between 0 and 1 for $name, " *
                "not $(dosing.coverage)"
        )
    )
    for (what, value, none) in (
            (:dose_delay, dosing.dose_delay, 0),
            (:delay_to_immunity, dosing.delay_to_immunity, 0), (:leaky_waning, dosing.waning, nothing),
        )
        value === none || (value isa Real && none isa Real && value == none) || throw(
            ArgumentError(
                "$engine cannot apply $(nameof(typeof(leaf))) with $what = " *
                    "$value: a dose protects at once, with probability leaky_efficacy"
            )
        )
    end
    _protection_ends(leaf) && throw(
        ArgumentError(
            "$engine cannot apply $name with an all_or_nothing_duration: " *
                "a dose protects at once and for good"
        )
    )
    _blocks_onward(leaf) && throw(
        ArgumentError(
            "$engine cannot apply $name with an infectiousness_efficacy: " *
                "a dose acts on susceptibility alone"
        )
    )
    return _Campaign(
        Float64(dosing.leaky_efficacy), window, budget, _dosing_rule(leaf), after,
        Float64(dosing.coverage)
    )
end

# A budget per group becomes one budget for each type, in the order of the
# types, checked against the groups of the population. A budget shared by the types
# stays as it is.
_by_type(c::_Campaign, population) = _by_type(c, c.budget.budget_per_period, population)
_by_type(c::_Campaign, ::Any, population) = c
function _by_type(c::_Campaign, pg::PerGroup, population)
    pg.group_key === :type || throw(
        ArgumentError(
            "a campaign that doses a population reads a `PerGroup` budget by its types, " *
                "so it needs `group_key = :type`, not `:$(pg.group_key)`"
        )
    )
    _group_budgets(pg, population)
    budgets = [_for_resource(c.budget, name) for name in _group_names(population)]
    return _Campaign(c.leaky_efficacy, c.window, budgets, c.dosing, c.after, c.coverage)
end

# The number of the `n` people who accept a dose. As on the individual path,
# a person who declines is dropped before the budget is spent, so refusals use
# none of it. Each person accepts independently, and the accepters are drawn
# because rounding would drop small groups on every day. The three counts come
# from disjoint parts of the group, which keeps them consistent.
function _accepting(rng::AbstractRNG, c::_Campaign, susceptibles, protected, size)
    c.coverage >= 1 && return susceptibles, protected, size
    others = max(size - susceptibles - protected, 0)
    sus = rand(rng, Binomial(max(susceptibles, 0), c.coverage))
    prot = rand(rng, Binomial(max(protected, 0), c.coverage))
    return sus, prot, sus + prot + rand(rng, Binomial(others, c.coverage))
end

# The doses a campaign gives to each type between `t0` and `t1`. With
# `CarryOver` (or a single budget, `period = Inf`) unused doses of earlier
# periods are given as soon as the window opens, so the doses given by a time
# are the cumulative budget of the periods begun by then, none before the
# window opens. Without it, each period's own budget is given in the period.
# Only whole doses are given.
function _interval_doses(c::_Campaign, t0::Real, t1::Real, cc = c.budget)
    s, e = c.window
    a = max(t0, s)
    b = min(t1, e)
    b > a || return 0
    if _carries_over(cc) || isinf(cc.period)
        before = a <= s ? 0.0 : _doses_by(cc, a)
        return max(0, floor(Int, _doses_by(cc, b)) - floor(Int, before))
    end
    first_period = _periods_begun(cc, a)
    last_period = _periods_begun(cc, b) - 1
    total = sum(
        (_period_budget(cc.budget_per_period, k * cc.period) for k in first_period:last_period);
        init = 0.0
    )
    return floor(Int, total)
end

# The number of periods that start before `t`, with a little slack so a time
# that is a whole number of periods is not pushed into the next one.
_periods_begun(cc::CapacityConstrained, t) = max(0, ceil(Int, t / cc.period - 1.0e-9))

function _doses_by(cc::CapacityConstrained, t)
    isinf(cc.period) && return t > 0 ? _period_budget(cc.budget_per_period, 0.0) : 0.0
    return sum(
        (_period_budget(cc.budget_per_period, k * cc.period) for k in 0:(_periods_begun(cc, t) - 1));
        init = 0.0
    )
end
"""
    doses_between(budget, t0, t1; group = nothing) -> Float64

The whole doses given in the periods that begin in `[t0, t1)` by `budget`, the
[`CapacityConstrained`](@ref) that a
[`population_ledger`](@ref EpiBranch.population_ledger) receives. The result
is always a `Float64`, so that it can hold `Inf` as well as a whole count. A
budget with no `period` gives its doses at time 0. For a [`PerGroup`](@ref)
budget, `group` names the group to read. An unlimited budget
(`budget_per_period = Inf`) gives `Inf` if a period begins in the interval and
`0.0` otherwise.
"""
function doses_between(budget::CapacityConstrained, t0::Real, t1::Real; group = nothing)
    budget.budget_per_period isa PerGroup && group === nothing && throw(
        ArgumentError("`doses_between` needs `group` for a `PerGroup` budget")
    )
    cc = _for_resource(budget, group)
    hi, lo = _doses_by(cc, t1), _doses_by(cc, t0)
    if isinf(hi)
        # An unlimited budget gives unlimited doses in any period that begins
        # in the interval; the cumulative difference is undefined (`Inf - Inf`).
        begun(t) = isinf(cc.period) ? Int(t > 0) : _periods_begun(cc, t)
        return isinf(lo) && begun(t1) <= begun(t0) ? 0.0 : Inf
    end
    return Float64(max(0, floor(Int, hi) - floor(Int, lo)))
end

_doses_of(c::_Campaign, cc::CapacityConstrained, t0, t1, used) =
    _doses_left(c, cc, t0, t1, only(used))
_doses_of(c::_Campaign, budgets::AbstractVector, t0, t1, used) =
    [_doses_left(c, b, t0, t1, u) for (b, u) in zip(budgets, used)]

# With `CarryOver` (or a single budget) the doses not yet given, up to the end
# of the interval; without it, only those of the interval.
function _doses_left(c::_Campaign, cc::CapacityConstrained, t0, t1, used)
    (_carries_over(cc) || isinf(cc.period)) || return _interval_doses(c, t0, t1, cc)
    s, e = c.window
    b = min(t1, e)
    return b > s ? max(0, floor(Int, _doses_by(cc, b)) - used) : 0
end

_split_by_size(rng, doses, sizes) =
    length(sizes) == 1 ? [doses] : rand(rng, Multinomial(doses, sizes ./ sum(sizes)))
