"""
    containment_probability(states::Vector{<:AbstractSimulationState}; max_cases=nothing)

Containment probability: the proportion of simulated outbreaks that died out,
from a vector of simulations such as `simulate(model, n)`. Returns a named
tuple `(; n_contained, n, proportion, mcse, posterior)`: the number of
contained outbreaks, the number simulated, their ratio, the Monte
Carlo standard error `sqrt(p * (1 - p) / n)` of that ratio, and the posterior
for the underlying probability, `Beta(n_contained + 0.5, n - n_contained + 0.5)`,
which is the Jeffreys prior `Beta(0.5, 0.5)` updated with the runs. Any
quantile of it can be reported. The `mcse` is 0 when every run is contained,
but the posterior still has width. Both reflect
simulation error only and ignore uncertainty in the parameters of the model.
To compare two scenarios, use [`containment_difference`](@ref). An outbreak still
going when the simulation stopped (at `max_cases`, `max_time` or
`max_generations`) counts as not contained.

With `max_cases`, an outbreak that reached that many cases also counts as not
contained, even if it then died out. `nothing`, the default, and `NoCases()` set no cap. Pass the cap used in `simulate`, so that
outbreaks large enough to reach it count as uncontrolled.

The event is extinction before the cap. ringbp's `extinct_prob` instead counts
an outbreak as extinct if it has no new cases in a window of weeks (weeks 12 to
16 by default) and it stays under the case cap. The two can disagree for slowly
dying outbreaks: one that still has cases in the window but dies out later
(after week 16, say) counts as contained here but not in ringbp. To use the
ringbp event, take
`is_extinct(state; by_week = 12:16, max_cases)` over the states, or look at
[`weekly_incidence`](@ref).

This is the simulation estimate. [`probability_contain`](@ref) gives the
closed-form value for negative binomial offspring with simple control
(`ind_control`, `pop_control`), and
[`extinction_probability`](@ref) the probability that transmission dies out
from a single case.

# Examples

```julia
model = ModelSpec(
    BranchingProcess(NegBin(2.5, 0.16), Gamma(2.0, 3.0));
    attributes = clinical_presentation(incubation_period = LogNormal(1.6, 0.5)),
    interventions = [Isolation(delay = Exponential(2.0),
        duration = Inf)]
)
states = simulate(model, 1000; max_cases = 5000)
containment_probability(states; max_cases = 5000).proportion
```
"""
function containment_probability(
        states::Vector{<:AbstractSimulationState};
        max_cases::Union{Int, Nothing, NoCases} = nothing
    )
    cap = _as_cap(max_cases)
    n_contained = count(s -> _is_contained(s, cap), states)
    return _binomial_estimate(n_contained, length(states))
end

"""
    containment_probability(model, n::Int; max_cases, rng, parallel=false, ...)

The containment probability over `n` outbreaks simulated from `model`, returned
as above. It takes the keywords of `simulate(model, n)`. Simulated as individuals, it gives for the same `rng` the same answer as `containment_probability(simulate(model, n; kwargs...);
max_cases)`. Each outbreak is checked once it has run and then discarded, so
memory holds one outbreak at a time. Use it when only the containment
probability is needed. A model that qualifies for the count-level path
(see [`simulate`](@ref)) is simulated as daily counts, with the same
distribution but not the same draws.

# Examples

```julia
model = ModelSpec(
    BranchingProcess(NegBin(2.5, 0.16), Gamma(2.0, 3.0));
    attributes = clinical_presentation(incubation_period = LogNormal(1.6, 0.5)),
    interventions = [Isolation(delay = Exponential(2.0),
        duration = Inf)]
)
containment_probability(model, 10_000; max_cases = 5000)
```
"""
function containment_probability(
        model::Union{TransmissionModel, ModelSpec}, n::Int; kwargs...
    )
    cap = _as_cap(get(kwargs, :max_cases, nothing))
    contained = _contained_each(model, n, cap; kwargs...)
    return _binomial_estimate(count(contained), n)
end

"""
    containment_difference(a, b; max_cases=nothing, paired=false)

The difference in containment probability between two sets of simulations,
`a` minus `b`, each a vector of [`SimulationState`](@ref)s or
[`CountSimulationState`](@ref)s. Returns a named
tuple `(; difference, mcse, a, b, paired)`, where `a` and `b` are the
proportions contained and `mcse` is the Monte Carlo standard error of the
difference. It reflects simulation error only.

Set `paired = true` when the two sets were run with shared random numbers
(for example `rng = CommonRandomNumbers(1)`, see [`CommonRandomNumbers`](@ref))
and so have the same number of runs in the same order. The `mcse` is then the
standard deviation of the per-run differences over `sqrt(n)`. This is lower
than the unpaired value only as far as the two sets of runs stay coupled, and
at present they stop sharing draws at the first infection an intervention
prevents (see
[#1103](https://github.com/epiforecasts/EpiBranch.jl/issues/1103)). Otherwise
the sets are treated as independent and may differ in size, and the `mcse` combines the
standard errors of the two proportions.

`max_cases` is applied to both sets, as in [`containment_probability`](@ref).

# Examples

```julia
base = simulate(model, 500; max_cases = 500, rng = CommonRandomNumbers(1))
treated = simulate(treated_model, 500; max_cases = 500, rng = CommonRandomNumbers(1))
containment_difference(treated, base; max_cases = 500, paired = true)
```
"""
function containment_difference(
        a::Vector{<:AbstractSimulationState}, b::Vector{<:AbstractSimulationState};
        max_cases::Union{Int, Nothing, NoCases} = nothing, paired::Bool = false
    )
    cap = _as_cap(max_cases)
    ca = [_is_contained(s, cap) for s in a]
    cb = [_is_contained(s, cap) for s in b]
    return _contained_difference(ca, cb, paired)
end

"""
    containment_difference(model_a, model_b, n::Int; paired=false, seed=1, kwargs...)

The difference in containment probability between two models, `model_a` minus
`model_b`, over `n` outbreaks simulated from each. It returns the same named
tuple as the method for vectors of simulations. Only whether each run was
contained is kept, as in `containment_probability(model, n)`, so memory holds
one outbreak at a time. The keywords of `simulate(model, n)` apply to both
models.

With `paired = true` both models run from `CommonRandomNumbers(seed)` (see
[`CommonRandomNumbers`](@ref)), and `rng` cannot also be given. Otherwise the
runs are independent and use `rng` for both, one after the other.

# Examples

```julia
containment_difference(treated_model, model, 10_000; max_cases = 500, paired = true)
```
"""
function containment_difference(
        model_a::Union{TransmissionModel, ModelSpec},
        model_b::Union{TransmissionModel, ModelSpec}, n::Int;
        paired::Bool = false, seed::Integer = 1, kwargs...
    )
    if paired && haskey(kwargs, :rng)
        throw(ArgumentError("`rng` cannot be set with `paired = true`; use `seed`."))
    end
    cap = _as_cap(get(kwargs, :max_cases, nothing))
    function contained(model)
        opts = paired ? (; kwargs..., rng = CommonRandomNumbers(seed)) : (; kwargs...)
        return _contained_each(model, n, cap; opts...)
    end
    ca = contained(model_a)
    cb = contained(model_b)
    return _contained_difference(ca, cb, paired)
end

function _contained_difference(
        ca::AbstractVector{Bool}, cb::AbstractVector{Bool}, paired::Bool
    )
    paired && length(ca) != length(cb) && throw(
        ArgumentError(
            "Paired comparison needs the same number of runs, got $(length(ca)) and $(length(cb))."
        )
    )
    ea = _binomial_estimate(count(ca), length(ca))
    eb = _binomial_estimate(count(cb), length(cb))
    mcse = if paired
        diffs = Int.(ca) .- Int.(cb)
        length(diffs) > 1 ? std(diffs) / sqrt(length(diffs)) : 0.0
    else
        sqrt(ea.mcse^2 + eb.mcse^2)
    end
    return (;
        difference = ea.proportion - eb.proportion, mcse,
        a = ea.proportion, b = eb.proportion, paired,
    )
end

function _binomial_estimate(k::Int, n::Int)
    n > 0 || throw(ArgumentError("At least one simulation is needed."))
    p = k / n
    return (;
        n_contained = k, n, proportion = p, mcse = sqrt(p * (1 - p) / n),
        posterior = Beta(k + 0.5, n - k + 0.5),
    )
end

_is_contained(s::AbstractSimulationState, cap) = s.extinct && !_check_max_cases(s, cap)

# Whether each of `n` runs was contained, run as counts where `simulate` would.
function _contained_each(model, n::Int, cap; kwargs...)
    o = merge(
        (;
            n_initial = nothing, initial_cases = nothing, index_types = nothing,
            max_cases = missing, max_generations = missing,
            max_time = nothing, stopping_rules = nothing, condition = nothing,
            rng = Random.default_rng(), parallel = false,
        ), NamedTuple(kwargs)
    )
    o = merge(
        o, NamedTuple{(:max_cases, :max_generations)}(
            _resolve_caps(process_of(model), o.max_cases, o.max_generations)
        )
    )
    rule = _count_route(
        model, o.initial_cases, o.index_types, o.max_cases, o.max_generations,
        o.max_time, o.stopping_rules, o.condition, o.rng; default_generations = true
    )
    rule === nothing &&
        return _simulate_each(s -> _is_contained(s, cap), Bool, model, n; kwargs...)
    process = process_of(model)
    validate_process_windows(process, progression(process))
    _warn_incomplete_terminal_coverage(progression(process))
    sim_opts = _build_sim_opts(
        process, o.n_initial, o.initial_cases, o.index_types, o.max_cases,
        o.max_generations, o.max_time, o.stopping_rules
    )
    run(rng) = _is_contained(
        _simulate_counts(
            model, rule, sim_opts.n_initial, o.max_time, o.max_cases, rng,
            o.max_generations, sim_opts.index_types
        ), cap
    )
    o.parallel && Threads.nthreads() > 1 &&
        return _simulate_n_threaded(run, Bool, n, o.rng)
    return [run(_replicate_rng(o.rng, i)) for i in 1:n]
end

# `nothing` and `NoCases()` both mean no cap.
_as_cap(::Union{Nothing, NoCases}) = NoCases()
_as_cap(cap::Int) = cap

"""Whether a simulation has exceeded the max_cases cap (false if no cap)."""
_check_max_cases(::AbstractSimulationState, ::NoCases) = false
_check_max_cases(state::AbstractSimulationState, cap::Int) = state.cumulative_cases >= cap

"""
    is_extinct(state::SimulationState; by_week=nothing, max_cases=nothing)

Whether one simulated outbreak died out.

- With no keywords: `true` if the outbreak ended with no cases left to infect
  anyone before the simulation stopped.
- `by_week = 12`: `true` if no case has symptom onset in week 12;
  `by_week = 12:16`: none in weeks 12 to 16.
- `max_cases`: an outbreak that reached this many cases counts as not extinct.

Weeks are 7-day blocks counted from day 0 of the simulation (week 1 is days 0
to 6). A case without an onset time, such as an asymptomatic case, is placed
by its infection time instead, as in [`weekly_incidence`](@ref).

# Examples

```julia
using Statistics
model = ModelSpec(
    BranchingProcess(NegBin(1.2, 0.5), Gamma(2.0, 3.0));
    attributes = clinical_presentation(incubation_period = LogNormal(1.6, 0.5))
)
states = simulate(model, 100; max_time = 140.0)
mean(is_extinct.(states; by_week = 12:20))   # share with no onsets in weeks 12-20
```
"""
function is_extinct(
        state::SimulationState;
        by_week::Union{Int, UnitRange{Int}, Nothing} = nothing,
        max_cases::Union{Int, Nothing, NoCases} = nothing
    )
    _check_max_cases(state, _as_cap(max_cases)) && return false

    by_week === nothing && return state.extinct

    # Week-based extinction, binned on onset (with infection fallback) to match
    # the docstring and `weekly_incidence`.
    weeks = by_week isa Int ? (by_week:by_week) : by_week
    for ind in individuals(state)
        !is_infected(ind) && continue
        t = _onset_or_infection(ind)
        isfinite(t) || continue
        week_num = div(floor(Int, t), 7) + 1
        week_num in weeks && return false
    end
    return true
end

"""
    generation_R(state::SimulationState)

The ratio of the number of cases in each generation to the number in the
generation before, in one simulated outbreak. Returns a DataFrame with
columns `generation` (`g`) and `offspring_ratio` (cases in generation `g + 1`
divided by cases in generation `g`).

This differs from the time-varying reproduction number `Rt` estimated from an
incidence time series; the two coincide only under strong assumptions. Use it
to see how transmission falls from one generation to the next in a
simulation, for example through depletion of susceptibles or interventions.

In a run stopped by `max_cases` or `max_time`, the cases of the last
generations have not made all their contacts, so the ratios for those
generations are right-truncated and fall towards 0. A run bounded by
`max_generations` alone (with `max_cases = nothing`) gives complete ratios up
to the bound.
"""
function generation_R(state::SimulationState)
    # Single-pass: count infected individuals per generation
    gen_counts = Dict{Int, Int}()
    for ind in individuals(state)
        is_infected(ind) || continue
        g = ind.generation
        gen_counts[g] = get(gen_counts, g, 0) + 1
    end

    isempty(gen_counts) && return DataFrame(
        generation = Int[], offspring_ratio = Float64[]
    )
    max_gen = maximum(keys(gen_counts))

    generations = Int[]
    ratios = Float64[]
    for g in 0:(max_gen - 1)
        n_parents = get(gen_counts, g, 0)
        n_parents == 0 && continue
        n_children = get(gen_counts, g + 1, 0)
        push!(generations, g)
        push!(ratios, n_children / n_parents)
    end

    return DataFrame(generation = generations, offspring_ratio = ratios)
end

"""
    weekly_incidence(state::SimulationState; by=_onset_or_infection,
                     reference_date::Date=Date(2020, 1, 1))

Weekly case counts from one simulated outbreak, the epidemic curve a
surveillance system would plot. Returns a DataFrame with columns `week` (the
date of the Monday starting each week, counted from `reference_date` as
simulation day 0) and `cases`. Weeks with no cases are left out.

`by` selects the date used to place a case in a week. The default is symptom
onset, or infection time for a case without an onset time. A
[`TransitionCount`](@ref) places a case at the time it reached that state, and
a case that never reached it is left out:

- `TransitionCount(:infection)`: infection time.
- `TransitionCount(:reporting)`: reporting time, set by [`Reporting`](@ref).
- `TransitionCount(:admission)`, or any other recorded state.

A function of the case, `ind -> time`, is also accepted.
"""
function weekly_incidence(
        state::SimulationState;
        by::Union{TransitionCount, Function} = _onset_or_infection,
        reference_date::Date = Date(2020, 1, 1)
    )
    # Skip non-finite times: `NaN` (no such field) and `Inf` (an unreached
    # state, e.g. an unreported case whose `:reporting_time` keeps its
    # default). `Day(floor(Int, Inf))` would otherwise throw.
    times = filter(
        isfinite,
        [_case_time(by, ind) for ind in individuals(state) if is_infected(ind)]
    )
    dates = [reference_date + Day(floor(Int, t)) for t in times]
    df = DataFrame(week = [d - Day(dayofweek(d) - 1) for d in dates])
    return sort!(combine(groupby(df, :week), nrow => :cases), :week)
end

"""
    weekly_incidence(df::AbstractDataFrame; date=:date_onset)

Weekly case counts from a table with one row per case, such as a
[`linelist`](@ref) or observed surveillance data. `date` names the column
that places a case in a week. The result has the columns `week` and `cases`
of the `SimulationState` method. Rows with a `missing` date are left out,
unlike the `SimulationState` method, which places a case without an onset
by its infection time.
"""
function weekly_incidence(df::AbstractDataFrame; date::Symbol = :date_onset)
    dates = Date.(collect(skipmissing(df[!, date])))
    weeks = DataFrame(week = [d - Day(dayofweek(d) - 1) for d in dates])
    return sort!(combine(groupby(weeks, :week), nrow => :cases), :week)
end

"""
    weekly_incidence(states::Vector{<:SimulationState}; by=_onset_or_infection,
                     reference_date::Date=Date(2020, 1, 1))

Weekly case counts across several simulated outbreaks, such as the output of
`simulate(model, n)`. Returns a DataFrame with columns `sim_id` (the position
of the outbreak in `states`), `week` and `cases`, with `by` and
`reference_date` as for a single outbreak.

Every outbreak has a row for every week from the first to the last week in
which any outbreak has a case, and a week with no cases in an outbreak is
counted as 0. Quantiles over outbreaks, as [`summarise`](@ref) takes them,
need those zeros: dropping the empty weeks would leave only the outbreaks that
had cases in the week and bias the quantiles upwards. An outbreak that ended
early keeps its zeros up to the last week of the longest one.
"""
function weekly_incidence(
        states::Vector{<:SimulationState};
        by::Union{TransitionCount, Function} = _onset_or_infection,
        reference_date::Date = Date(2020, 1, 1)
    )
    tables = [weekly_incidence(s; by, reference_date) for s in states]
    populated = filter(!isempty, tables)
    isempty(populated) &&
        return DataFrame(sim_id = Int[], week = Date[], cases = Int[])

    first_week = minimum(t.week[1] for t in populated)
    last_week = maximum(t.week[end] for t in populated)
    all_weeks = collect(first_week:Week(1):last_week)
    n_weeks = length(all_weeks)

    sim_ids = Int[]
    weeks = Date[]
    cases = Int[]
    for (i, t) in enumerate(tables)
        counts = zeros(Int, n_weeks)
        for r in eachrow(t)
            counts[div(Dates.value(r.week - first_week), 7) + 1] = r.cases
        end
        append!(sim_ids, fill(i, n_weeks))
        append!(weeks, all_weeks)
        append!(cases, counts)
    end
    return DataFrame(sim_id = sim_ids, week = weeks, cases = cases)
end

"""
    incidence(state::SimulationState; interval=7, by=_onset_or_infection,
              reference_date::Date=Date(2020, 1, 1), range=nothing,
              cumulative=false, by_generation=false)
    incidence(states::Vector{<:SimulationState}; kwargs...)

Case counts in bins of `interval` days: the epidemic curve of one simulated
outbreak, or of several. Returns a DataFrame with columns `date` (the first day
of each bin) and `cases`, plus `generation` when `by_generation = true` and
`sim_id` (the position of the outbreak in `states`) for a vector of outbreaks.
A bin with no cases has a row with 0. Tables from different runs therefore have
the same rows and line up.

- `interval`: the bin width in days, `1` for daily counts and `7` for weekly. With
  a multiple of 7 the bins start on a Monday, as in [`weekly_incidence`](@ref);
  otherwise they start at `reference_date`, simulation day 0.
- `by`: the date used to place a case in a bin, as in [`weekly_incidence`](@ref), for
  example `TransitionCount(:infection)`.
- `range`: a tuple of dates `(first, last)`. The bins are those containing these
  two dates. Cases outside them are not counted. By default the bins run
  from the first to the last bin with a case in any of the outbreaks.
- `cumulative`: if `true`, `cases` is the running total up to and including each
  bin, within each outbreak (and generation). A `range` that starts after the
  first case counts only from its start.
- `by_generation`: if `true`, there is one row for every generation, from 0 to the
  latest generation of any outbreak, in every bin. This is the count by
  generation that `aggregate(by = "generation")` gives in epichains.

Without any case and without `range`, the table is empty.

# Examples

```julia
states = simulate(model, 100; max_time = 84.0)
incidence(states; interval = 1)                       # daily counts, one table
incidence(states[1]; cumulative = true, by_generation = true)
```
"""
function incidence(
        state::SimulationState;
        interval::Integer = 7,
        by::Union{TransitionCount, Function} = _onset_or_infection,
        reference_date::Date = Date(2020, 1, 1),
        range::Union{Nothing, Tuple{Date, Date}} = nothing,
        cumulative::Bool = false,
        by_generation::Bool = false
    )
    return select!(
        _incidence([state]; interval, by, reference_date, range, cumulative, by_generation),
        Not(:sim_id)
    )
end

function incidence(
        states::Vector{<:SimulationState};
        interval::Integer = 7,
        by::Union{TransitionCount, Function} = _onset_or_infection,
        reference_date::Date = Date(2020, 1, 1),
        range::Union{Nothing, Tuple{Date, Date}} = nothing,
        cumulative::Bool = false,
        by_generation::Bool = false
    )
    return _incidence(states; interval, by, reference_date, range, cumulative, by_generation)
end

function _incidence(states; interval, by, reference_date, range, cumulative, by_generation)
    interval >= 1 || throw(ArgumentError("incidence: interval must be at least 1 day"))
    range === nothing || range[1] <= range[2] ||
        throw(ArgumentError("incidence: range must be (first, last) with first <= last"))

    # Bins start on a Monday for whole weeks, so that `interval = 7` matches
    # `weekly_incidence`.
    origin = interval % 7 == 0 ?
        reference_date - Day(dayofweek(reference_date) - 1) : reference_date
    bin_of(d::Date) = fld(Dates.value(d - origin), interval)

    bins = [Int[] for _ in states]
    gens = [Int[] for _ in states]
    for (i, s) in enumerate(states), ind in individuals(s)
        is_infected(ind) || continue
        t = _case_time(by, ind)
        isfinite(t) || continue
        push!(bins[i], bin_of(reference_date + Day(floor(Int, t))))
        push!(gens[i], ind.generation)
    end

    if range === nothing
        all_bins = reduce(vcat, bins; init = Int[])
        isempty(all_bins) && return _empty_incidence(by_generation)
        first_bin, last_bin = extrema(all_bins)
    else
        first_bin, last_bin = bin_of(range[1]), bin_of(range[2])
    end
    n_bins = last_bin - first_bin + 1
    all_gens = reduce(vcat, gens; init = Int[])
    n_gens = by_generation ? (isempty(all_gens) ? 1 : maximum(all_gens) + 1) : 1

    sim_ids = Int[]
    dates = Date[]
    generations = Int[]
    cases = Int[]
    for i in eachindex(states)
        counts = zeros(Int, n_bins, n_gens)
        for (b, g) in zip(bins[i], gens[i])
            first_bin <= b <= last_bin || continue
            counts[b - first_bin + 1, by_generation ? g + 1 : 1] += 1
        end
        cumulative && (counts = cumsum(counts; dims = 1))
        for g in 1:n_gens, k in 1:n_bins
            push!(sim_ids, i)
            push!(dates, origin + Day((first_bin + k - 1) * interval))
            push!(generations, g - 1)
            push!(cases, counts[k, g])
        end
    end
    out = DataFrame(sim_id = sim_ids, date = dates, generation = generations, cases = cases)
    by_generation || select!(out, Not(:generation))
    return out
end

function _empty_incidence(by_generation::Bool)
    out = DataFrame(sim_id = Int[], date = Date[], generation = Int[], cases = Int[])
    by_generation || select!(out, Not(:generation))
    return out
end

"""
    summarise(df::AbstractDataFrame; value=:cases, by=:week,
              probs=[0.025, 0.25, 0.5, 0.75, 0.975])

Quantiles of `value` across the simulated outbreaks in `df`, one row per
distinct value of the `by` column. `df` has one row per outbreak (`sim_id`)
and time, as `weekly_incidence(states)` returns, or one row per outbreak, as
a table of outbreak sizes or durations. Returns a DataFrame with the `by`
column(s), `n_sim` (the number of outbreaks in that group) and one column per
probability in `probs`, named `q` followed by the percentage with the
decimal point written `_` (`q2_5` for 0.025, `q50` for 0.5). The default `probs`
give the median with 50% and 95% bands.

`by` is a column name, a vector of names, or `Symbol[]` for a single summary
over the whole table, such as the distribution of outbreak sizes from
`chain_statistics(states)` with `value = :size`. The quantiles are of the rows
as given. A table with a row missing for an outbreak and time summarises only the
outbreaks that have one, so zero-fill counts first, as `weekly_incidence(states)` does.

# Examples

```julia
states = simulate(model, 1000; max_time = 84.0)
summarise(weekly_incidence(states))                    # median and 50%, 95% bands per week
summarise(chain_statistics(states); value = :size, by = Symbol[])
```
"""
function summarise(
        df::AbstractDataFrame;
        value::Symbol = :cases,
        by::Union{Symbol, AbstractVector{Symbol}} = :week,
        probs::AbstractVector{<:Real} = [0.025, 0.25, 0.5, 0.75, 0.975]
    )
    all(p -> 0 <= p <= 1, probs) ||
        throw(ArgumentError("summarise: probs must lie in [0, 1]"))
    keys_by = by isa Symbol ? [by] : collect(by)
    names = [_quantile_name(p) for p in probs]
    ps = collect(probs)
    compute(v) = (; n_sim = length(v), (nm => quantile(v, p) for (nm, p) in zip(names, ps))...)

    if isempty(keys_by)
        return DataFrame([compute(df[!, value])])
    end
    out = combine(groupby(df, keys_by), value => compute => AsTable)
    return sort!(out, keys_by)
end

_quantile_name(p::Real) =
    Symbol("q", replace(replace(string(round(100 * p; digits = 6)), r"\.0$" => ""), "." => "_"))

function _onset_or_infection(ind)
    v = get(ind.state, :onset_time, NaN)
    return v isa Real && !isnan(v) ? float(v) : ind.infection_time
end

_case_time(by::TransitionCount, ind) = _state_time(ind, by.at)
_case_time(by, ind) = float(by(ind))

"""
    scenario_sweep(params::Dict{Symbol, Vector}; n_runs=500, rng=Random.default_rng(), sim_kwargs...)

Containment probability for every combination of scenarios. Each row of the
returned DataFrame holds one combination of the listed values and its
[`containment_probability`](@ref) over `n_runs` simulated outbreaks of a
[`BranchingProcess`](@ref).

`params` maps each setting to the values to try. It must include
`:offspring` (offspring distributions) and may include `:generation_time`,
`:interventions` (each value is a vector of interventions applied together),
`:attributes` and `:population_size`. Those five are the only axes the sweep
varies, and any other key is rejected, including settings that do change a
simulation, such as `:progression`. Settings that apply to every run, such as
`max_cases`, are passed once as keywords. A setting that is a sweep axis is
given as a vector even when there is only one value to use. To vary anything
else, or to summarise something other than containment, use the method that
takes a function from a parameter row to a model.

```julia
results = scenario_sweep(
    Dict(
        :offspring => [NegBin(2.5, 0.16), NegBin(1.5, 0.5)],
        # Each value is a whole stack of interventions, so one vector per delay.
        :interventions => [
            [Isolation(delay = Exponential(d), duration = 7.0)]
                for d in [1.0, 5.0]
        ],
        :attributes => [clinical_presentation(incubation_period = LogNormal(1.6, 0.5))],
        # Without a generation time every secondary case is infected at its
        # infector's own infection time, and an isolation that starts later
        # has nothing left to prevent.
        :generation_time => [LogNormal(1.6, 0.5)],
    );
    n_runs = 200, max_cases = 500
)
```

Four combinations, so four rows.
"""
function scenario_sweep(
        params::Dict{Symbol, <:AbstractVector};
        n_runs::Int = 500,
        n_sim::Union{Int, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng(),
        sim_kwargs...
    )
    n_runs = _n_runs(n_runs, n_sim, :scenario_sweep)
    haskey(params, :offspring) || throw(ArgumentError("params must include :offspring"))
    recognised = (
        :offspring, :generation_time, :interventions, :attributes,
        :population_size,
    )
    unknown = setdiff(keys(params), recognised)
    isempty(unknown) || throw(
        ArgumentError(
            "scenario_sweep: unrecognised parameter key(s) $(collect(unknown)). " *
                "Recognised sweep axes are $(collect(recognised)); a simulation control " *
                "(e.g. max_cases) is not swept — pass it once through the keyword arguments."
        )
    )

    keys_ordered = collect(keys(params))
    value_lists = [params[k] for k in keys_ordered]
    combinations = Iterators.product(value_lists...)

    rows = Dict{Symbol, Vector{Any}}(k => Any[] for k in keys_ordered)
    rows[:containment_probability] = Any[]

    for combo in combinations
        vals = Dict(k => v for (k, v) in zip(keys_ordered, combo))

        offspring = vals[:offspring]
        gt = get(vals, :generation_time, NoGenerationTime())
        interventions = get(vals, :interventions, AbstractIntervention[])
        attributes = get(vals, :attributes, NoAttributes())
        pop_size = get(vals, :population_size, NoPopulation())

        model = ModelSpec(
            BranchingProcess(offspring, gt; population_size = pop_size);
            interventions, attributes
        )

        for k in keys_ordered
            push!(rows[k], vals[k])
        end
        push!(
            rows[:containment_probability],
            containment_probability(model, n_runs; rng = rng, sim_kwargs...).proportion
        )
    end

    return DataFrame(rows)
end

"""
    scenario_sweep(build, rows; summary, n_runs=500, rng=Random.default_rng(), sim_kwargs...)

Run a scenario once per row of parameters and summarise each. `build` takes a
row and returns the model to simulate, a [`ModelSpec`](@ref) or any
[`TransmissionModel`](@ref). The process, the progression, the
interventions and any parameter inside a delay distribution can all vary. `rows`
is any iterable of `NamedTuple`s or `DataFrameRow`s, such as the rows of a
DataFrame of posterior or literature draws.

Each row's `n_runs` outbreaks are simulated with `sim_kwargs` (the keywords of
[`simulate`](@ref)`(model, n)`) and passed to `summary`, a function of the
`Vector` of [`SimulationState`](@ref)s. It returns a `NamedTuple`, whose
entries become columns next to the row's own, or a single value, stored in a
`:summary` column. The default is the row's
[`containment_probability`](@ref).

`rng` is one generator shared by all rows, which draw different random
numbers. To compare rows on the same ones, pass a function returning a fresh
generator. It is called once per row, for example
`() -> CommonRandomNumbers(1)`; see [`CommonRandomNumbers`](@ref).

```julia
draws = DataFrame(R = [1.5, 2.0, 2.5], k = [0.3, 0.5, 0.2])
results = scenario_sweep(
    row -> ModelSpec(
        BranchingProcess(NegBin(row.R, row.k), LogNormal(1.6, 0.5));
        progression = [Recovery(delay = Exponential(2.0))],
        attributes = clinical_presentation(incubation_period = LogNormal(1.6, 0.5))
    ),
    eachrow(draws);
    summary = states -> (; max_cases_seen = maximum(s.cumulative_cases for s in states)),
    n_runs = 200, max_cases = 500, rng = () -> CommonRandomNumbers(1)
)
```
"""
function scenario_sweep(
        build, rows;
        summary = nothing,
        n_runs::Int = 500,
        n_sim::Union{Int, Nothing} = nothing,
        rng = Random.default_rng(),
        sim_kwargs...
    )
    n_runs = _n_runs(n_runs, n_sim, :scenario_sweep)
    cap = _as_cap(get(sim_kwargs, :max_cases, nothing))
    summarise = something(
        summary,
        states -> (; containment_probability = containment_probability(states; max_cases = cap).proportion)
    )
    out = NamedTuple[]
    for row in rows
        params = NamedTuple(row)
        model = build(row)
        run_rng = rng isa AbstractRNG ? rng : rng()
        states = simulate(model, n_runs; rng = run_rng, sim_kwargs...)
        result = summarise(states)
        result = result isa NamedTuple ? result : (; summary = result)
        push!(out, merge(params, result))
    end
    return DataFrame(out)
end
