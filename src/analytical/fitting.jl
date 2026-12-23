# ── Unified loglikelihood interface ───────────────────────────────────

import Distributions: loglikelihood

"""
    loglikelihood(data::OffspringCounts, offspring::Distribution)

Log-likelihood of observed numbers of secondary cases when every case's count
follows the offspring distribution `offspring`, such as `NegBin(R, k)`.
Maximise it over R and k to estimate them; see [`OffspringCounts`](@ref) for
an example.
"""
function loglikelihood(data::OffspringCounts, offspring::Distribution)
    return sum(logpdf(offspring, x) for x in data.data)
end

"""
    loglikelihood(data::OffspringCounts, offspring::AbstractVector{<:Distribution})

Log-likelihood of observed numbers of secondary cases when each case has its
own offspring distribution, one per count in `data`. Use it to let R depend on
case characteristics, as in a regression: `NegBin.(exp.(X * β), k)` for a
matrix `X` of case characteristics and coefficients `β`. The dot after a
function name applies it to each element, like vectorised R code.

For data that list only cases who infected at least one person, condition on
that with `truncated.(offspring, 1, Inf)` (or `truncated(dist, 1, Inf)` with a
single distribution).

# Examples

```julia
counts = OffspringCounts([0, 1, 4, 0, 2])
μ = [0.5, 0.8, 3.0, 0.5, 1.2]
loglikelihood(counts, NegBin.(μ, 0.5))
```
"""
function loglikelihood(data::OffspringCounts, offspring::AbstractVector{<:Distribution})
    length(offspring) == length(data.data) || throw(
        ArgumentError(
            "offspring must have the same length as data " *
                "($(length(data.data))); got $(length(offspring))"
        )
    )
    return sum(logpdf(d, x) for (d, x) in zip(offspring, data.data))
end

"""
    loglikelihood(data::ChainSizes, offspring::Poisson; prob_concluded = nothing)
    loglikelihood(data::ChainSizes, offspring::NegativeBinomial; prob_concluded = nothing)

Log-likelihood of observed chain sizes under the exact chain-size distribution
for Poisson or negative binomial offspring, the two families whose chain-size
law is known in closed form. Clusters with several index cases are handled
through the `seeds` of [`ChainSizes`](@ref). For a mixture across clusters,
pass a [`ClusterMixed`](@ref) instead.

By default every cluster is assumed to be over, and each contributes the
probability of its final size, `log P(X = x_i | seeds_i)`.

For real-time data, `prob_concluded` gives for each cluster the probability
`π_i` that it is over. A cluster that may still grow contributes

    L_i = π_i · P(X = x_i | seeds_i) + (1 − π_i) · P(X ≥ x_i | seeds_i)

that is, its final size is either the observed size or larger.
[`end_of_outbreak_probability`](@ref) computes `π_i` from the generation-time
distribution and the time since the last case.

This mixture is an approximation. It treats whether a cluster is over as an
independent event with probability `π_i`, and so does not use the fact that no
case has occurred for the time since the last one. For a single-case cluster
the exact probability of the data is `E[S(τ)^N]`, with `S` the generation-time
survival function and `N` the number of secondary cases, which for negative
binomial offspring is `(k / (k + R (1 − S(τ))))^k`. The two can differ
noticeably, most when `τ` is short. `π_i` also depends on `R` and `k`, so when
fitting those, recompute it at every parameter value (for example with
`end_of_outbreak_probability(R, k, generation_time, τs)`) rather than passing
it once as fixed data. A `π_i` fixed at one parameter value biases the fit.

For data recorded only once a chain reaches a given size, pass
`observe(chain_size_distribution(offspring), MinimumSize(k))` instead of
`offspring`.

# Examples

```julia
data = ChainSizes([1, 1, 3, 1, 5, 2, 1, 8])
Rs = 0.05:0.05:0.95
R_hat = Rs[argmax([loglikelihood(data, NegBin(R, 0.5)) for R in Rs])]
```
"""
function loglikelihood(
        data::ChainSizes, offspring::Distribution;
        prob_concluded::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    dist = chain_size_distribution(offspring)
    return _chain_size_loglik(dist, data; prob_concluded)
end

"""
    loglikelihood(data::ChainSizes, d::ChainSizeLaw; prob_concluded = nothing)

Log-likelihood of observed chain sizes under any [`ChainSizeLaw`](@ref), such
as an [`IndexChainSize`](@ref), a [`TruncatedChainSize`](@ref) (what
[`observe`](@ref) returns for a [`MinimumSize`](@ref) observation), or a
[`ThinnedChainSize`](@ref) (what `observe` returns for under-reporting). This
one method covers every built-in chain-size law and any user-defined one, so
`loglikelihood(data, observe(law, obs))` works regardless of `obs`.
"""
function loglikelihood(
        data::ChainSizes, d::ChainSizeLaw;
        prob_concluded::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    return _chain_size_loglik(d, data; prob_concluded)
end

"""
    _chain_size_loglik(dist, data::ChainSizes; prob_concluded = nothing)

Sum over clusters of the chain-size log-likelihood under `dist`: each
cluster's `log P(X = x_i | seeds_i)`, or with `prob_concluded` the mixture
`π_i · P(X = x_i) + (1 − π_i) · P(X ≥ x_i)` for clusters that may still grow.
"""
function _chain_size_loglik(
        dist, data::ChainSizes;
        prob_concluded::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    if prob_concluded !== nothing && length(prob_concluded) != length(data.data)
        throw(
            ArgumentError(
                "prob_concluded must have the same length as data " *
                    "($(length(data.data))); got $(length(prob_concluded))"
            )
        )
    end
    # Chain-size data repeat a few small sizes many times. Evaluate each
    # distinct (size, seeds) pair once.
    if prob_concluded === nothing
        first_term = _chain_size_logpdf(dist, data.table_sizes[1], data.table_seeds[1])
        total = data.table_counts[1] * first_term
        for j in 2:length(data.table_sizes)
            total += data.table_counts[j] *
                _chain_size_logpdf(dist, data.table_sizes[j], data.table_seeds[j])
        end
        return total
    end
    first_val = _chain_size_logpdf(dist, data.data[1], data.seeds[1])
    total = zero(first_val)
    for i in eachindex(data.data)
        lc = _chain_size_logpdf(dist, data.data[i], data.seeds[i])
        π_i = prob_concluded[i]
        (0 <= π_i <= 1) ||
            throw(ArgumentError("prob_concluded[$i] = $(π_i) is not in [0, 1]"))
        term = if π_i >= one(π_i)
            lc
        elseif π_i <= zero(π_i)
            _chain_size_right_tail_logprob(dist, data.data[i], data.seeds[i])
        else
            lo = _chain_size_right_tail_logprob(dist, data.data[i], data.seeds[i])
            _logsumexp2(log(π_i) + lc, log1p(-π_i) + lo)
        end
        total += term
    end
    return total
end

"""AD-compatible binary log-sum-exp."""
function _logsumexp2(a, b)
    m = max(a, b)
    isinf(m) && return m
    return m + log(exp(a - m) + exp(b - m))
end

"""
    loglikelihood(data::ChainSizeClasses, offspring::Distribution)
    loglikelihood(data::ChainSizeClasses, d::ChainSizeLaw)

Log-likelihood of chain sizes recorded in classes
([`ChainSizeClasses`](@ref)): `Σᵢ counts[i] log P(lower[i] ≤ X ≤ upper[i])`
under the chain-size distribution of `offspring`, or directly under any
[`ChainSizeLaw`](@ref) `d`, such as a [`TruncatedChainSize`](@ref) or
[`ThinnedChainSize`](@ref).

# Examples

```julia
data = ChainSizeClasses([1, 2, 10], [1, 9, Inf], [120, 40, 5])
loglikelihood(data, NegBin(0.5, 0.3))
```
"""
function loglikelihood(data::ChainSizeClasses, offspring::Distribution)
    dist = chain_size_distribution(offspring)
    return _chain_size_classes_loglik(dist, data)
end

function loglikelihood(data::ChainSizeClasses, d::ChainSizeLaw)
    return _chain_size_classes_loglik(d, data)
end

"""
    _chain_size_class_logprob(dist, lower, upper)

Internal: `log P(lower ≤ X ≤ upper)` under the chain-size law `dist`, as the
log of the sum of its PMF over the class (or, for `upper == Inf`, the
right-tail log-probability already used by [`_chain_size_right_tail_logprob`](@ref)).
"""
function _chain_size_class_logprob(dist, lower::Integer, upper::Real)
    isinf(upper) && return _chain_size_right_tail_logprob(dist, lower, 1)
    p = sum(pdf(dist, j) for j in lower:Int(upper))
    return p > 0 ? log(p) : oftype(p, -Inf)
end

"""
    _chain_size_classes_loglik(dist, data::ChainSizeClasses)

Sum over classes of `counts[i] * log P(lower[i] ≤ X ≤ upper[i])` under the
chain-size law `dist`.
"""
function _chain_size_classes_loglik(dist, data::ChainSizeClasses)
    first_val = _chain_size_class_logprob(dist, data.lower[1], data.upper[1])
    total = zero(first_val)
    for i in eachindex(data.lower)
        lp = _chain_size_class_logprob(dist, data.lower[i], data.upper[i])
        total += data.counts[i] == 0 ? zero(lp) : data.counts[i] * lp
    end
    return total
end

# AD-compatible chain length: PGF iteration on the offspring's own PGF.
"""
    loglikelihood(data::ChainLengths, offspring::Poisson; n_initial = 1)
    loglikelihood(data::ChainLengths, offspring::NegativeBinomial; n_initial = 1)
    loglikelihood(data::ChainLengths, offspring::GeneratingFunctionOffspring; n_initial = 1)

Log-likelihood of observed chain lengths under the exact chain-length
distribution for Poisson, negative binomial or
[`GeneratingFunctionOffspring`](@ref) offspring. Only defined when R
is below 1, since above it chains can go on for ever.

`n_initial` is the number of independent seeds each chain started from. Its
length is the longest of `n_initial` single-seed chains, so its CDF is the
single-seed CDF raised to the power `n_initial`.
"""
function loglikelihood(
        data::ChainLengths,
        offspring::Union{Poisson, NegativeBinomial, GeneratingFunctionOffspring};
        n_initial::Int = 1
    )
    R = _law_mean(offspring)
    R < 1 ||
        throw(ArgumentError("chain length distribution only defined for subcritical process (R < 1)"))
    G(s) = _pgf(offspring, s)
    return _chain_length_ll_pgf(data.data, G, typeof(G(zero(R))); n_initial)
end

# Simulation estimate of the chain-size or chain-length log-likelihood under
# any transmission model, with its interventions.
function _sim_loglikelihood(
        observed, process, column::Symbol, min_val::Int;
        interventions, attributes, progression, observation, recorder,
        sim_opts, n_runs, rng
    )
    states = _simulate_n(
        process, n_runs, sim_opts; interventions, attributes,
        progression, observation, recorder, rng
    )
    sim_values = Int[]
    # Track which simulations hit the case cap (right-censored)
    censored = Bool[]
    cap = _case_cap(sim_opts)
    for state in states
        cs = chain_statistics(state)
        vals = getproperty(cs, column)
        isempty(vals) && continue
        # A multi-seed cluster is one simulation: its longest chain (one per
        # seed) is the cluster's observed value, instead of reporting each
        # seed's chain separately.
        push!(sim_values, maximum(vals))
        # A length run is censored whichever rule stopped it, because its value
        # is the length reached. A size run is censored only by the case cap.
        push!(
            censored,
            !state.extinct && (column === :length || state.cumulative_cases >= cap)
        )
    end
    # For lengths the cap counts cases, so a capped run is only known to be
    # at least as long as the length it had reached.
    return _empirical_ll(
        observed, sim_values; min_val, censored, cap,
        censored_at_value = column === :length
    )
end

# Chain sizes counted from each case's `:reported` flag, written by
# `Reporting` during the progression pass, by `apply_observation!`
# afterwards for an observation model, or both.
function _reported_chain_sizes(state)
    counts = Dict{Int, Int}()
    for ind in individuals(state)
        (is_infected(ind) && get(ind.state, :reported, false)) || continue
        counts[ind.chain_id] = get(counts, ind.chain_id, 0) + 1
    end
    return collect(values(counts))
end

# Observed chain sizes for one simulated state, one entry per seed chain.
# The caller sums these to the cluster's total and checks it against a
# `MinimumSize` threshold with `_meets_min_size`. With `NoObservation` and no
# `Reporting` step in `progression`, detection is not thinned at all, so
# every infected case counts; otherwise only `:reported` cases do.
function _sim_chain_sizes(state, obs::MinimumSize, progression)
    return any(_is_reporting, progression) ?
        _reported_chain_sizes(state) : chain_statistics(state).size
end
function _sim_chain_sizes(state, obs, progression)
    if obs isa NoObservation && !any(_is_reporting, progression)
        return chain_statistics(state).size
    end
    return _reported_chain_sizes(state)
end

# Whether a cluster's summed size would have been recorded under `obs`.
# `TruncatedChainSize` (what `observe` builds from `MinimumSize`) conditions
# on the cluster's total across its seed chains being at least `min_size`,
# not on each seed chain individually, so the simulation path must filter the
# same total it sums and reports.
_meets_min_size(::ObservationModel, total::Int) = true
_meets_min_size(obs::MinimumSize, total::Int) = total >= obs.min_size

# The smallest size an observation could have recorded, which the empirical
# likelihood bins from.
_observed_min_size(::ObservationModel) = 1
_observed_min_size(o::MinimumSize) = o.min_size

"""
    loglikelihood(data::ChainSizes, model::TransmissionModel; kwargs...)
    loglikelihood(data::ChainSizes, spec::ModelSpec; kwargs...)

Log-likelihood of observed chain sizes. With no interventions and a
single-type offspring law, uses the analytical chain-size distribution
thinned by a `Reporting` step's detection probability and transformed by the
observation ([`observe`](@ref)). A model with interventions takes the closed
form only when they all have one and no stopping keyword (`max_cases`,
`max_generations`, `max_time`, `stopping_rules`) is given, because the closed
form cannot censor a capped run. Otherwise it simulates and compares the
reported chain sizes against the data, honouring `data.seeds` and
`prob_concluded` as described below. The interventions, progression,
attributes and observation come from the process for a bare model, or from
the spec for a [`ModelSpec`](@ref).

On the simulation path, clusters are drawn grouped by seed count: for each
distinct value in `data.seeds`, `n_runs` simulations are run with that many
index cases, and each simulation's chains are summed to a single cluster
size (as [`chain_size_distribution`](@ref)'s `rand` does), so a multi-seed
cluster is compared against simulated clusters with the same number of
seeds rather than against single-seed ones. `prob_concluded`, when given, is
the real-time per-cluster mixture `π_i · P(X = x_i) + (1 − π_i) · P(X ≥ x_i)`
taken against the simulated clusters' empirical distribution.

Sizes in the sparse upper tail of the simulated draws are pooled and evaluated
with a geometric tail fitted to them, so an observed size that no simulation
reached still carries information about the parameters. The estimate is still
approximate: a geometric tail is lighter than the true chain-size tail near
criticality, and large `n_runs` is needed to estimate R tightly. Where the
model has a closed form, prefer it.
"""
function loglikelihood(data::ChainSizes, m::Union{TransmissionModel, ModelSpec}; kwargs...)
    # Take the closed form before the parts of the model go to the simulating
    # core. The exact path then never passes the process through a call that
    # only the simulation needs. A model without interventions reads its law
    # directly. This keeps the type of the law known to reverse-mode AD, which
    # the list of interventions would hide behind an abstract element type.
    if _has_closed_form_law(m)
        if isempty(interventions(m))
            exact = _exact_chain_size_loglik(data, m, single_type_offspring(process(m)); kwargs...)
            exact === nothing || return exact
        elseif !_has_stopping_keywords(; kwargs...)
            # A capped run is right-censored, which the closed form cannot
            # represent. Such a run is simulated.
            exact = _exact_chain_size_loglik(data, m, _closed_form_law(m); kwargs...)
            exact === nothing || return exact
        end
    end
    return _chain_size_model_loglik(
        data, process(m), interventions(m), attributes(m),
        progression(m), observation(m), recorder(m); kwargs...
    )
end

# Whether a call names any of the keywords that stop a simulation early.
function _has_stopping_keywords(;
        max_cases = missing, max_generations = missing, max_time = nothing,
        stopping_rules = nothing, kwargs...
    )
    return !(ismissing(max_cases) || isnothing(max_cases) || max_cases isa NoCases) ||
        !(ismissing(max_generations) || isnothing(max_generations)) ||
        max_time !== nothing || stopping_rules !== nothing
end

# The exact log-likelihood under the law `offspring`, or `nothing` where the
# reporting layers have no closed form for it.
function _exact_chain_size_loglik(data::ChainSizes, m, offspring; kwargs...)
    folded = _exact_reported_chain_size(
        offspring, progression(m), observation(m), attributes(m)
    )
    folded === nothing && return nothing
    return _chain_size_closed_loglik(data, observe(folded, observation(m)); kwargs...)
end

# Both paths accept the same keywords. The simulation ones are ignored here;
# only `prob_concluded` matters to the exact law.
function _chain_size_closed_loglik(
        data::ChainSizes, dist;
        max_cases::Union{Int, Nothing, NoCases, Missing} = missing,
        max_generations::Union{Int, Nothing, Missing} = missing,
        max_time::Union{Real, Nothing} = nothing,
        stopping_rules::Union{Vector{<:AbstractStoppingRule}, Nothing} = nothing,
        n_runs::Int = 10_000,
        n_sim::Union{Int, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng(),
        prob_concluded::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    _n_runs(n_runs, n_sim, :loglikelihood)
    _check_prob_concluded(prob_concluded, data)
    return _chain_size_loglik(dist, data; prob_concluded)
end

function _check_prob_concluded(prob_concluded, data::ChainSizes)
    if prob_concluded !== nothing && length(prob_concluded) != length(data.data)
        throw(
            ArgumentError(
                "prob_concluded must have the same length as data " *
                    "($(length(data.data))); got $(length(prob_concluded))"
            )
        )
    end
    return nothing
end

# Shared core: evaluate `data` against `process` with the modelling layers
# passed explicitly. A bare process supplies its own layers and a `ModelSpec`
# supplies those of the spec. It simulates; the exact path is taken before it.
function _chain_size_model_loglik(
        data::ChainSizes, process, ivs, attrs, prog, obs, rec;
        max_cases::Union{Int, Nothing, NoCases, Missing} = missing,
        max_generations::Union{Int, Nothing, Missing} = missing,
        max_time::Union{Real, Nothing} = nothing,
        stopping_rules::Union{Vector{<:AbstractStoppingRule}, Nothing} = nothing,
        n_runs::Int = 10_000,
        n_sim::Union{Int, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng(),
        prob_concluded::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    n_runs = _n_runs(n_runs, n_sim, :loglikelihood)
    _check_prob_concluded(prob_concluded, data)
    return _simulated_chain_size_loglik(
        data, process, ivs, attrs, prog, obs, rec,
        max_cases, max_generations, max_time, stopping_rules, n_runs, rng, prob_concluded
    )
end

# Separate function so the Enzyme extension can give it a rule.
@noinline function _simulated_chain_size_loglik(
        data, process, ivs, attrs, prog, obs, rec,
        max_cases, max_generations, max_time, stopping_rules, n_runs, rng, prob_concluded
    )
    # No closed form: simulate clusters grouped by seed count, one batch of
    # `n_runs` runs per distinct value in `data.seeds`, so a k-seed cluster is
    # compared against simulated clusters that also start from k index cases
    # rather than against single-seed ones.
    max_cases, max_generations = _resolve_caps(process, max_cases, max_generations)
    total = 0.0
    for k in sort(unique(data.seeds))
        group = findall(==(k), data.seeds)
        sim_opts = _build_sim_opts(
            process, k, nothing, nothing, max_cases, max_generations, max_time, stopping_rules
        )
        states = _simulate_n(
            process, n_runs, sim_opts;
            interventions = ivs, attributes = attrs,
            progression = prog, observation = obs, recorder = rec, rng
        )
        cap = _case_cap(sim_opts)
        sim_values = Int[]
        censored = Bool[]
        for state in states
            # A multi-seed cluster is one simulation: its chains (one per
            # seed) are summed to the cluster's total observed size, rather
            # than reported as separate single-seed sizes, and a `MinimumSize`
            # threshold is checked against that same total.
            vals = _sim_chain_sizes(state, obs, prog)
            isempty(vals) && continue
            cluster_size = sum(vals)
            _meets_min_size(obs, cluster_size) || continue
            push!(sim_values, cluster_size)
            push!(censored, !state.extinct && state.cumulative_cases >= cap)
        end
        group_prob_concluded = prob_concluded === nothing ? nothing : prob_concluded[group]
        total += _empirical_ll(
            data.data[group], sim_values;
            min_val = _observed_min_size(obs), censored, cap,
            prob_concluded = group_prob_concluded
        )
    end
    return total
end

"""
    loglikelihood(data::ChainLengths, model::TransmissionModel; kwargs...)
    loglikelihood(data::ChainLengths, spec::ModelSpec; kwargs...)

Log-likelihood of observed chain lengths under a model, including its
interventions. Exact when there are no interventions, the offspring
distribution is Poisson or negative binomial, and R is below 1; otherwise
estimated from `n_runs` simulated outbreaks (keywords as for chain sizes).
`n_initial` is the number of independent seeds the chains started from, and
applies on both paths. Not available with an observation model or a
`Reporting` probability below 1 because a chain with undetected cases has no
well-defined observed length.

The simulation stops runs on `max_generations` (default 100). Because a cap on
cases does not fix a chain's length, `max_cases` is refused. A run still going at the stop is right-censored at the length it had
reached, so it counts towards the right tail of observed lengths above that
length. A run is also censored in the same way once it reaches 100 000 cases,
which keeps memory bounded for a model whose cases grow without limit. Lower
`max_generations` to stop such runs sooner.
"""
function loglikelihood(data::ChainLengths, m::Union{TransmissionModel, ModelSpec}; kwargs...)
    # As for chain sizes, the exact path is taken before the simulating core.
    if _has_closed_form_law(m) && _has_chain_length_law(_closed_form_law(m)) &&
            (isempty(interventions(m)) || !_has_stopping_keywords(; kwargs...))
        return _chain_length_closed_loglik(
            data, _closed_form_law(m), attributes(m), progression(m), observation(m);
            kwargs...
        )
    end
    return _chain_length_model_loglik(
        data, process(m), interventions(m), attributes(m),
        progression(m), observation(m), recorder(m); kwargs...
    )
end

# Reported share of cases: the `Reporting` probability times the
# symptomatic share when it reports from onset. Chain lengths are simulated, so
# the closed-form guards of `_effective_reporting_probability` do not apply.
function _chain_length_reporting_share(prog, attrs)
    ρ = _reporting_probability(prog)
    ρ === nothing && return nothing
    r = only(filter(t -> reporting_probability(t) !== nothing, prog))
    from = reporting_from(r)
    if from isa Symbol && _resolved_key(from) === :onset_time
        builders = attrs isa NoAttributes ? () :
            attrs isa Union{Tuple, AbstractVector} ? Tuple(attrs) : (attrs,)
        laws = filter(!isnothing, map(onset_law, builders))
        length(laws) == 1 || throw(
            ArgumentError(
                "A Reporting step from onset needs exactly one " *
                    "attribute that defines `onset_law` to read the symptomatic " *
                    "share from; this model has $(length(laws))"
            )
        )
        prob_asymptomatic = only(laws)[2]
        prob_asymptomatic isa Real || throw(
            ArgumentError(
                "A Reporting step from onset needs a fixed " *
                    "prob_asymptomatic, not a per-case function"
            )
        )
        ρ *= 1 - prob_asymptomatic
    end
    return ρ
end

function _chain_length_assert_full_reporting(prog, attrs)
    ρ = _chain_length_reporting_share(prog, attrs)
    (ρ === nothing || ρ >= 1) && return nothing
    throw(
        ArgumentError(
            "Chain length with Reporting is not defined: " *
                "per-case detection does not give a well-defined chain " *
                "length. Use ChainSizes, or a model with full reporting."
        )
    )
end

_has_chain_length_law(offspring::Union{Poisson, NegativeBinomial}) = mean(offspring) < 1
_has_chain_length_law(offspring::GeneratingFunctionOffspring) = offspring.mean < 1
_has_chain_length_law(_) = false

# Safety stop for runs whose cases grow geometrically (R above 1). Runs it
# stops are right-censored at the length reached, as with any other stop.
const _LENGTH_SAFETY_MAX_CASES = 100_000

function _chain_length_closed_loglik(
        data::ChainLengths, offspring, attrs, prog, obs;
        n_initial::Int = 1,
        max_cases::Union{Int, Nothing, NoCases} = nothing,
        max_generations::Union{Int, Nothing, Missing} = missing,
        max_time::Union{Real, Nothing} = nothing,
        stopping_rules::Union{Vector{<:AbstractStoppingRule}, Nothing} = nothing,
        n_runs::Int = 10_000,
        n_sim::Union{Int, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng()
    )
    _n_runs(n_runs, n_sim, :loglikelihood)
    _check_chain_length_model(attrs, prog, obs, max_cases, n_initial)
    return loglikelihood(data, offspring; n_initial)
end

function _check_chain_length_model(attrs, prog, obs, max_cases, n_initial)
    max_cases isa Union{Nothing, NoCases} || throw(
        ArgumentError(
            "loglikelihood(ChainLengths, model) does not take `max_cases`: " *
                "a cap on cases does not fix a chain's length. " *
                "Use `max_generations` instead."
        )
    )
    obs isa NoObservation || throw(
        ArgumentError(
            "loglikelihood(ChainLengths, model with $(typeof(obs))) " *
                "is not defined: per-case detection does not give a well-defined chain " *
                "length. Use ChainSizes, or a model with no observation."
        )
    )
    _chain_length_assert_full_reporting(prog, attrs)
    n_initial >= 1 || throw(ArgumentError("n_initial must be ≥ 1"))
    return nothing
end

function _chain_length_model_loglik(
        data::ChainLengths, process, ivs, attrs, prog, obs, rec;
        n_initial::Int = 1,
        max_cases::Union{Int, Nothing, NoCases} = nothing,
        max_generations::Union{Int, Nothing, Missing} = missing,
        max_time::Union{Real, Nothing} = nothing,
        stopping_rules::Union{Vector{<:AbstractStoppingRule}, Nothing} = nothing,
        n_runs::Int = 10_000,
        n_sim::Union{Int, Nothing} = nothing,
        rng::AbstractRNG = Random.default_rng()
    )
    n_runs = _n_runs(n_runs, n_sim, :loglikelihood)
    _check_chain_length_model(attrs, prog, obs, max_cases, n_initial)
    return _simulated_chain_length_loglik(
        data, process, ivs, attrs, prog, obs, rec,
        n_initial, max_generations, max_time, stopping_rules, n_runs, rng
    )
end

function _simulated_chain_length_loglik(
        data, process, ivs, attrs, prog, obs, rec,
        n_initial, max_generations, max_time, stopping_rules, n_runs, rng
    )
    _, max_generations = _resolve_caps(process, missing, max_generations)
    sim_opts = _build_sim_opts(
        process, n_initial, nothing, nothing, _LENGTH_SAFETY_MAX_CASES,
        max_generations, max_time, stopping_rules
    )
    return _sim_loglikelihood(
        data.data, process, :length, 0;
        interventions = ivs, attributes = attrs, progression = prog,
        observation = obs, recorder = rec, sim_opts, n_runs, rng
    )
end

# ── Helpers ──────────────────────────────────────────────────────────

"""Empirical log-likelihood with Laplace smoothing, a parametric tail and
right-censoring.

Simulated sizes below a tail threshold `x0` are evaluated by their smoothed
frequencies. At and above `x0`, where simulated counts are too sparse to rank
observed sizes, the pooled tail mass is spread by a geometric law fitted to the
simulated sizes above `x0`. This gives an observed size that no simulation
reached a probability that depends on the parameter, instead of a fixed
pseudo-count.
`x0` is the `_TAIL_MIN_COUNT`-th largest simulated size, so the tail pools at
least that many draws.

When `censored` is provided, simulated values flagged as censored contribute
to P(size >= cap) rather than P(size = cap). Observed values at or above
`cap` are evaluated as P(size >= cap).

With `censored_at_value = true` the cap is ignored and each censored value is
instead a lower bound on that run's true value. The probabilities come from a
product-limit (Kaplan-Meier) estimator. A censored run informs the hazard at
every value up to its censoring point, and its mass moves to the larger values.
From the `_TAIL_MIN_COUNT`-th largest uncensored value upwards the hazard is
held at a constant, the geometric tail of the uncensored case, fitted to the
events and exposure there. A value that no run reached is then evaluated by the
fitted tail. This needs at least `_TAIL_MIN_COUNT` uncensored runs.

`prob_concluded`, when given (one value per observation, in `[0, 1]`), mixes
each observation's point mass with its right tail under the same simulated
empirical law, exactly as the analytical [`_chain_size_loglik`](@ref)
mixture does: `π_i · P(X = x_i) + (1 − π_i) · P(X ≥ x_i)`.
"""
function _empirical_ll(
        observed, simulated;
        min_val::Int = 0,
        censored::Vector{Bool} = Bool[],
        cap::Int = typemax(Int),
        censored_at_value::Bool = false,
        prob_concluded::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    isempty(simulated) && return -Inf
    n_total = length(simulated)

    if censored_at_value
        max_val = max(maximum(observed), maximum(simulated))
        counts = zeros(Int, max_val - min_val + 1)
        censored_counts = zeros(Int, length(counts))
        for (i, s) in enumerate(simulated)
            if !isempty(censored) && censored[i]
                censored_counts[s - min_val + 1] += 1
            else
                counts[s - min_val + 1] += 1
            end
        end
        return _empirical_ll_censored_at_value(
            observed, counts, censored_counts, min_val, prob_concluded
        )
    end

    uncensored = Int[]
    n_censored = 0
    for (i, s) in enumerate(simulated)
        if !isempty(censored) && censored[i]
            n_censored += 1
        else
            push!(uncensored, s)
        end
    end

    # Tail threshold: the sparse upper end of the simulated sizes is pooled.
    x0 = min_val
    if length(uncensored) >= _TAIL_MIN_COUNT
        x0 = max(min_val, partialsort(uncensored, _TAIL_MIN_COUNT; rev = true))
    end
    n_head = x0 - min_val
    counts = zeros(Int, n_head)
    n_tail = 0
    excess = 0
    for s in uncensored
        if s >= x0
            n_tail += 1
            excess += s - x0
        else
            counts[s - min_val + 1] += 1
        end
    end
    # Geometric tail on x0, x0 + 1, ...: smoothed mean excess μ, ratio q.
    μ = (excess + 1) / (n_tail + 1)
    q = μ / (1 + μ)
    tail_mass = n_tail + 1
    n_cens_mass = n_censored > 0 ? n_censored + 1 : 0
    denom = n_total + n_head + 1 + (n_censored > 0 ? 1 : 0)

    # Right-censored draws are size ≥ cap, so they belong to the tail of
    # every bin at or below the cap.
    log_right_tail(x) = x >= x0 ?
        log((tail_mass * q^(x - x0) + n_cens_mass) / denom) :
        log((sum(@view counts[(x - min_val + 1):end]) + (n_head - (x - min_val)) + tail_mass + n_cens_mass) / denom)

    ll = 0.0
    for (i, x) in enumerate(observed)
        at_cap = x >= cap && n_censored > 0
        if at_cap
            lc = log((n_censored + 1) / denom)
        else
            x < min_val && return -Inf
            lc = x >= x0 ?
                log(tail_mass * (1 - q) * q^(x - x0) / denom) :
                log((counts[x - min_val + 1] + 1) / denom)
        end
        if prob_concluded === nothing
            ll += lc
            continue
        end
        π_i = prob_concluded[i]
        (0 <= π_i <= 1) ||
            throw(ArgumentError("prob_concluded[$i] = $(π_i) is not in [0, 1]"))
        if π_i >= one(π_i)
            ll += lc
        elseif at_cap
            ll += lc
        else
            lo = log_right_tail(x)
            ll += π_i <= zero(π_i) ? lo : _logsumexp2(log(π_i) + lc, log1p(-π_i) + lo)
        end
    end
    return ll
end

# Empirical log-likelihood where each censored run is a lower bound on its own
# value (see `_empirical_ll`). A product-limit estimator gives the probability
# of each value: a run censored at c is at risk at every value up to c. It
# informs the hazard there and leaves the larger values to the runs still going.
# Each hazard is Laplace-smoothed, (events + 1) / (at risk + 2), to keep every
# value supported.
function _empirical_ll_censored_at_value(
        observed, counts, censored_counts, min_val, prob_concluded
    )
    n_bins = length(counts)
    # Runs still at risk at each value: uncensored at or above it, plus
    # censored at or above it.
    at_risk = reverse(cumsum(reverse(counts .+ censored_counts)))
    hazard = (counts .+ 1) ./ (at_risk .+ 2)
    # Tail start: the value of the `_TAIL_MIN_COUNT`-th largest uncensored run,
    # as for the uncensored path. Above it the product-limit hazards rest on a
    # handful of events, and values no run reached would be evaluated at the smoothing
    # prior alone. A constant hazard, the geometric tail, replaces them. Each
    # run adds exposure at every value from the tail start up to its own value,
    # and an event only if it is uncensored. With fewer uncensored runs there
    # is no tail to pool and the product-limit hazards stand.
    if sum(counts) >= _TAIL_MIN_COUNT
        n_above = 0
        i0 = 1
        for j in n_bins:-1:1
            n_above += counts[j]
            if n_above >= _TAIL_MIN_COUNT
                i0 = j
                break
            end
        end
        tail_events = sum(@view counts[i0:end])
        tail_exposure = sum(
            (j - i0 + 1) * (counts[j] + censored_counts[j]) for j in i0:n_bins
        )
        hazard[i0:end] .= (tail_events + 1) / (tail_exposure + 2)
    end
    # survival[j] = P(X >= value j) = prod_{k<j} (1 - hazard[k])
    survival = vcat(1.0, cumprod(1 .- hazard))[1:n_bins]
    ll = 0.0
    for (i, x) in enumerate(observed)
        idx = x - min_val + 1
        (idx < 1 || idx > n_bins) && return -Inf
        lc = log(hazard[idx] * survival[idx])
        if prob_concluded === nothing
            ll += lc
            continue
        end
        π_i = prob_concluded[i]
        (0 <= π_i <= 1) ||
            throw(ArgumentError("prob_concluded[$i] = $(π_i) is not in [0, 1]"))
        if π_i >= one(π_i)
            ll += lc
        else
            lo = log(survival[idx])
            ll += π_i <= zero(π_i) ? lo : _logsumexp2(log(π_i) + lc, log1p(-π_i) + lo)
        end
    end
    return ll
end

# Number of simulated sizes pooled into the parametric tail of `_empirical_ll`.
const _TAIL_MIN_COUNT = 20
