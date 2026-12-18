# ── The household-level offspring law ────────────────────────────────
#
# Between households the epidemic is a branching process whose unit is a whole
# household. The household-level offspring law is therefore a compound.
# Community contacts arrive at rate `global_rate` while any member is
# infectious. Given the total community-infectious person-time A of the
# household, the number of contacts is Poisson(global_rate · A), mixed over the
# law of A (the within-household epidemic). Each contact is taken to reach a
# fresh, fully susceptible household, the branching approximation the
# construction rests on.
#
# A community contact reaches a *person*, and with them their household. A
# household is therefore reached in proportion to its size times how common it
# is, and type is household size. The mean matrix `M[i, j]` (the expected number
# of size-`i` households infected by a size-`j` one) is a column depending only
# on the size of the parent times a row of size-biased weights that does not.
# Rank one collapses the multi-type threshold to a single weighted sum, R*, and
# makes the extinction probability a one-dimensional fixed point.

const _OffspringLaw = DiscreteNonParametric{Int, Float64, Vector{Int}, Vector{Float64}}

"""
The spread of infection between households, treating each infected household
as one "case": the distribution of how many other households one infected
household infects, from which the household reproduction number R* and the
probability that transmission between households dies out follow. Returned by
[`household_offspring`](@ref).

Households are grouped into types that share the same within-household
epidemic. With one contact-interval distribution shared by every pair, the
type is the household size. With a kernel that varies by pair, households are
the same type only when their kernels agree pair for pair; otherwise each is a
type of its own. The fields hold one entry per type, in increasing size order:

- `sizes`: the household size of each type.
- `households`: the ids of the model's households of each type.
- `mixing`: the probability that a community contact reaches a household of
  each type. A contact reaches a person, and with them their household, so this
  is proportional to the number of people living in households of that type.
- `laws`: for each type, the distribution of the number of households it
  infects, as a `DiscreteNonParametric`.
- `means`: the mean of each of those distributions, exact where the
  within-household calculation is, and taken from the simulated households
  otherwise (see [`household_offspring`](@ref)).
- `global_rate`: the community contact rate used.

[`reproduction_number`](@ref) gives R*, [`extinction_probability`](@ref) the
probability that transmission started by one infected household of each type
dies out, and [`household_offspring_law`](@ref) the offspring distribution
itself as a `Distributions.jl` distribution.
"""
struct HouseholdOffspring
    sizes::Vector{Int}
    households::Vector{Vector{Int}}
    mixing::Vector{Float64}
    laws::Vector{_OffspringLaw}
    means::Vector{Float64}
    global_rate::Float64
end

function Base.show(io::IO, o::HouseholdOffspring)
    print(io, "HouseholdOffspring(sizes=", unique(o.sizes))
    length(o.sizes) > length(unique(o.sizes)) && print(io, ", types=", length(o.sizes))
    return print(io, ", R*=", round(reproduction_number(o); digits = 3), ")")
end

"""
    household_offspring(model; global_rate, n_samples = 10_000, rng, tol, max_offspring)

Spread between households in the early phase of an epidemic: how many other
households one infected household goes on to infect. From the result,
[`reproduction_number`](@ref) gives the household reproduction number R* (the
epidemic can grow between households only if R* > 1) and
[`extinction_probability`](@ref) the chance that transmission between
households dies out. `model` is a [`HouseholdProcess`](@ref), or a
`ModelSpec` with one.

`global_rate` is the rate (per day) at which an infectious person makes
contacts *outside* their household. Early in an epidemic each such contact
reaches a susceptible person in a household not yet infected, so the number of
households one infected household infects is Poisson with mean `global_rate`
times the total time its members spend infectious. The result is a
[`HouseholdOffspring`](@ref) with that distribution for each household type,
and the probability that a community contact reaches each type (proportional
to the number of people in households of that type).

The household sizes come from the model, as do the natural history and
interventions: isolation shortens each case's infectious period in the
community and lowers R* as it lowers transmission in a simulation. Each newly
infected household starts with one index case, a member chosen at random, so
the process must have no [`IntroductionHazard`](@ref).

# Example

```julia
using EpiBranch, Distributions

model = ModelSpec(HouseholdProcess(fill(4, 1000), Exponential(1 / 0.5));
    progression = [Transition(:recovered; from = :infection, rate = 1 / 4,
        terminal = true)])

offspring = household_offspring(model; global_rate = 0.15)
reproduction_number(offspring)        # R*
extinction_probability(offspring)     # one per household type
household_offspring_law(offspring)    # distribution for a household reached by a community contact
```

# How it is calculated

The epidemic within each household is calculated exactly where a closed form
exists, and by simulating households otherwise. An exponential contact
interval and an exponential infectious period, with no interventions and no
attribute builder that can set susceptibility or infectiousness away from 1,
give an exact result. With a shared kernel, `n_samples` households of each
size are simulated. A covariate kernel `(infector, susceptible) -> Distribution`
has no closed form: the whole model is simulated as many times as it takes
to reach `n_samples` households (at least once). The epidemic in each
household follows the covariates of its members. Households with kernels
that agree pair for pair, in member order, share a type; the rest are
types of their own. When every household is its own type, as with a
continuous individual covariate, each type's distribution comes from those
few runs and is rough, while the overall distribution and R* average over
all of them. The step from household epidemic to number of households
infected is exact either way, so simulation error enters only through the
within-household epidemic.

With a shared kernel and no interventions the mean is exact whenever the
infectious period is a single delay in the progression, because the mean
total time infectious is then the mean final size times the mean infectious
period. An intervention cuts the window at a time that depends on the rest
of the case's timeline, so with one in the model the mean is simulated. The
same holds for an exponential kernel and infectious period, resolved exactly
by a Markov recursion instead: both that recursion and the exact mean treat
every member as equally susceptible and infectious. An attribute builder
that is not known to leave susceptibility and infectiousness alone (see
[`EpiBranch.offspring_law_unchanged`](@ref)) sends both to simulation too.
The exception is a large household with weak transmission and a random
infectious period, where the exact calculation loses accuracy and the mean
comes from the simulated households instead.

With a shared kernel the households of each size are simulated with
interchangeable members, so the natural history and interventions must treat
all members alike. A progression or attributes that read an individual's
covariates need the kernel given as a function, even a constant one such as
`(i, j) -> Exponential(3.0)`.

Each household is simulated on its own timeline, so interventions cannot be
wrapped in `Scheduled` or `CapacityConstrained`, directly or inside another
wrapper such as `OnRoutes`. To see what switching a policy on does, calculate this
twice, once without the intervention and once with it (unwrapped): the two R*
values are the reproduction numbers before and after the switch.

`tol` bounds the probability left in the tail beyond the returned range of
household counts, and `max_offspring` caps that range.
"""
function household_offspring(
        spec::ModelSpec{<:HouseholdProcess};
        global_rate::Real,
        n_samples::Int = 10_000,
        rng::AbstractRNG = Random.default_rng(),
        tol::Real = 1.0e-10,
        max_offspring::Int = 10_000
    )
    global_rate > 0 ||
        throw(ArgumentError("global_rate must be positive, got $global_rate"))
    n_samples >= 1 || throw(ArgumentError("n_samples must be ≥ 1"))
    process = spec.process
    community_hazard_active(_external_hazard(process)) && throw(
        ArgumentError(
            "the branching process over households starts each household from a single " *
                "index case, as a newly infected household does; build the process without " *
                "an `IntroductionHazard`"
        )
    )
    # Every household in the branching process over households starts its own
    # epidemic at its own time, so a gate on the population's clock or case count
    # has no counterpart; in the pooled sample it would switch on at an
    # arbitrary point set by `n_samples`.
    any(gates_on_population_clock, spec.interventions) && throw(
        ArgumentError(
            "an intervention that gates on the population's clock or case count (a " *
                "`Scheduled`, `CapacityConstrained` or `HeldCapacity`, alone or inside a " *
                "wrapper, or any type that does not declare `gates_on_population_clock` " *
                "as `false`) is refused, as the branching process over households has " *
                "no such clock. For R* before " *
                "and after the policy starts, call `household_offspring` once without the " *
                "intervention and once with it unwrapped"
        )
    )

    return _household_offspring(
        process.kernel, spec, Float64(global_rate);
        n_samples, rng, tol = Float64(tol), max_offspring
    )
end

# A community contact reaches a person, so a type is reached in proportion to the
# number of people in its households.
function _mixing(sizes, households)
    weights = sizes .* length.(households)
    return weights ./ sum(weights)
end

# A shared kernel: the within-household epidemic depends on the household only
# through its size, so size is the type.
function _household_offspring(
        kernel::ContinuousUnivariateDistribution,
        spec::ModelSpec, global_rate::Float64; n_samples::Int, rng::AbstractRNG,
        tol::Float64, max_offspring::Int
    )
    all_sizes = household_sizes(spec.process)
    sizes = sort(unique(all_sizes))
    households = [findall(==(n), all_sizes) for n in sizes]

    # The exact Markov recursion and `_mean_person_time` both treat every
    # member as equally susceptible and infectious; an attribute that can set
    # either away from 1 forfeits both, because the exact dispatch of `_size_offspring` and its
    # mean override key off the type of `window`.
    window = offspring_law_unchanged(spec.attributes) ? _window_length_law(spec) : nothing
    laws = _OffspringLaw[]
    means = Float64[]
    for n in sizes
        law, μ = _size_offspring(
            n, kernel, window, global_rate;
            spec, n_samples, rng, tol, max_offspring
        )
        push!(laws, law)
        push!(means, μ)
    end
    return HouseholdOffspring(
        sizes, households, _mixing(sizes, households), laws,
        means, global_rate
    )
end

# A pair-varying kernel: the epidemic depends on who the members are, so the
# model itself is simulated, often enough for `n_samples` households in all.
# Every layer then sees the model's own individuals, whatever it reads from them,
# and each type pools the person-time of all its households.
function _household_offspring(
        kernel, spec::ModelSpec, global_rate::Float64;
        n_samples::Int, rng::AbstractRNG, tol::Float64, max_offspring::Int
    )
    members = spec.process.members
    households = _kernel_types(kernel, members)
    sizes = [length(members[first(h)]) for h in households]

    runs = cld(n_samples, length(members))
    person_time = [Float64[] for _ in households]
    for _ in 1:runs
        pt = _simulated_person_time(spec, spec.process, rng)
        for (t, h) in enumerate(households)
            append!(person_time[t], view(pt, h))
        end
    end

    laws = [
        _law(_compound_poisson_pmf(pt, global_rate, tol, max_offspring))
            for pt in person_time
    ]
    means = [global_rate * mean(pt) for pt in person_time]
    return HouseholdOffspring(
        sizes, households, _mixing(sizes, households), laws,
        means, global_rate
    )
end

# Group households whose kernels agree for every ordered pair of members, in
# member order. Agreement is `===`, which for the immutable parametric
# distributions a kernel usually returns compares their parameters; anything it
# cannot compare that way leaves households apart, which costs simulation time
# and never mixes two different households.
function _kernel_types(kernel, members)
    index = IdDict{Any, Int}()
    types = Vector{Int}[]
    for (h, mem) in enumerate(members)
        key = (length(mem), Tuple(kernel(a, b) for a in mem for b in mem if a != b))
        t = get!(index, key) do
            push!(types, Int[])
            length(types)
        end
        push!(types[t], h)
    end
    return sort!(types; by = h -> (length(members[first(h)]), first(h)))
end

function household_offspring(process::HouseholdProcess; kwargs...)
    return household_offspring(ModelSpec(process); kwargs...)
end

"""
    reproduction_number(offspring::HouseholdOffspring)

R*, the household reproduction number: the mean number of other households
infected by one infected household early in the epidemic. Transmission between
households can grow only if R* exceeds 1. It averages the mean of each
household type over the probability that a community contact reaches that type.

Every household after the first is reached through a community contact with
one of its members, so its type does not depend on the type of the household
that infected it. The next-generation matrix over household types therefore
has rank one, and its dominant eigenvalue is this single weighted sum.
"""
reproduction_number(o::HouseholdOffspring) = sum(o.mixing .* o.means)

"""
    extinction_probability(offspring::HouseholdOffspring; tol = 1e-10, max_iter = 1000)

The probability that transmission between households, started by one infected
household, dies out without a major epidemic: one entry per household type
(see [`HouseholdOffspring`](@ref)).

Every household infected after the first is reached by a community contact, so
its type is drawn from the mixing probabilities whatever the type of the
household that infected it. The probability `s` that transmission from such a
household dies out is therefore the same for all of them and solves
`s = Σₙ mixing[n] · Gₙ(s)`, where `Gₙ` is the probability generating function of
the offspring distribution of type `n`. The answer for a first household of
type `n` is `Gₙ(s)`, which differs across types only through how many
households that first one infects.
"""
function extinction_probability(
        o::HouseholdOffspring;
        tol::Real = 1.0e-10, max_iter::Int = 1000
    )
    reproduction_number(o) <= 1 && return ones(length(o.sizes))
    s = 0.0
    converged = false
    for _ in 1:max_iter
        s_new = sum(o.mixing[i] * _pgf(o.laws[i], s) for i in eachindex(o.laws))
        converged = abs(s_new - s) < tol
        s = s_new
        converged && break
    end
    converged || @warn(
        "Fixed-point iteration for the extinction probability stopped after " *
            "$max_iter iterations without converging, which happens when the " *
            "reproduction number is close to 1. The result may be inaccurate; " *
            "raise `max_iter`.",
        maxlog = 1
    )
    return [_pgf(law, s) for law in o.laws]
end

"""
    epidemic_probability(offspring::HouseholdOffspring; kwargs...)

The probability that one infected household of each type in `offspring` starts
transmission between households that does not die out (one minus
[`extinction_probability`](@ref)).
"""
function epidemic_probability(o::HouseholdOffspring; kwargs...)
    return 1 .- extinction_probability(o; kwargs...)
end

"""
    household_offspring_law(offspring::HouseholdOffspring)
    household_offspring_law(offspring::HouseholdOffspring, size)

The distribution of the number of other households infected by one infected
household, as a `Distributions.jl` distribution: for a household of the given
`size`, or, with no size, for a household reached through a community contact,
which is the distribution every household after the first follows. When
several types share a size, as they can with a covariate kernel, the
distribution for that size mixes them, weighted by how likely a contact is to
reach each.

The distribution without a size treats households as the cases of a
single-type branching process, so it can be passed to `BranchingProcess` to
simulate chains of infected households.
"""
household_offspring_law(o::HouseholdOffspring) = _mixture(o.mixing, o.laws)

function household_offspring_law(o::HouseholdOffspring, size::Integer)
    types = findall(==(size), o.sizes)
    isempty(types) && throw(
        ArgumentError(
            "no households of size $size in this model (sizes: $(unique(o.sizes)))"
        )
    )
    length(types) == 1 && return o.laws[only(types)]
    return _mixture(o.mixing[types], o.laws[types])
end

function _mixture(weights, laws)
    n_max = maximum(length(probs(law)) for law in laws)
    p = zeros(n_max)
    for (w, law) in zip(weights, laws)
        for (k, pk) in zip(support(law), probs(law))
            p[k + 1] += w * pk
        end
    end
    return _law(p)
end

# ── Per-size offspring laws ──────────────────────────────────────────

# The offspring law of one household size under a shared kernel, and its mean.
# The route is chosen by dispatch on what the within-household epidemic is: an
# exponential contact interval racing an exponential infectious window is a
# Markov chain and is resolved exactly. Everything else is simulated: a
# non-exponential kernel or window, an interventions layer, or a window the
# progression does not make a single delay (signalled by a `nothing` window).
function _size_offspring(
        n::Int, kernel::Exponential, window::Exponential,
        global_rate::Float64; tol::Float64, max_offspring::Int, kwargs...
    )
    p = _markov_offspring_pmf(
        n, rate(kernel), rate(window), global_rate,
        tol, max_offspring
    )
    return _law(p), global_rate * _mean_person_time(n, kernel, window)
end

function _size_offspring(
        n::Int, kernel, window, global_rate::Float64;
        spec::ModelSpec, n_samples::Int, rng::AbstractRNG, tol::Float64,
        max_offspring::Int
    )
    sample = HouseholdProcess(
        fill(n, n_samples), kernel;
        from = spec.process.from, until = spec.process.until
    )
    person_time = _simulated_person_time(spec, sample, rng)
    # Compounding the Poisson analytically over the simulated person-times, rather
    # than drawing a count per household, leaves Monte Carlo error only in the
    # within-household epidemic.
    p = _compound_poisson_pmf(person_time, global_rate, tol, max_offspring)
    exact = _mean_person_time(n, kernel, window)
    μ = global_rate * (exact === nothing ? mean(person_time) : exact)
    return _law(p), μ
end

# A probability vector indexed from zero as a distribution over 0, 1, 2, ….
function _law(p::Vector{Float64})
    return DiscreteNonParametric(collect(0:(length(p) - 1)), p ./ sum(p))
end

function _pgf(law::_OffspringLaw, s::Real)
    return sum(pk * s^k for (k, pk) in zip(support(law), probs(law)))
end

# ── The Markovian household, resolved exactly ────────────────────────

# Probability of exactly `k` community contacts from a household of `n` members
# seeded with one case, when each ordered pair has an exponential contact
# interval of rate `β` and each case an exponential infectious window of rate `γ`.
#
# With both exponential, the household state (susceptibles left, infectives now,
# community contacts made so far) is a Markov chain: from a state with `s`
# susceptibles and `i` infectives the next event is a within-household infection
# at rate `β·s·i`, a removal at rate `γ·i` or a community contact at rate
# `global_rate·i`, and conditioning on which it is gives a recursion that runs
# over states in increasing `s` and `i` and increasing `k`. The `i` in every rate
# cancels, so the household's own clock never enters; only the competition
# between the three events does.
function _markov_offspring_pmf(
        n::Int, β::Real, γ::Real, global_rate::Real,
        tol::Float64, max_offspring::Int
    )
    k_max = min(max(16, ceil(Int, 4 * global_rate * n / γ)), max_offspring)
    while true
        p = _markov_pmf_upto(n, β, γ, global_rate, k_max)
        (sum(p) > 1 - tol || k_max >= max_offspring) && return p
        k_max = min(2 * k_max, max_offspring)
    end
    return
end

function _markov_pmf_upto(n::Int, β::Real, γ::Real, global_rate::Real, k_max::Int)
    # f[k + 1, s + 1, i + 1]: the probability of exactly `k` further community
    # contacts from the state with `s` susceptibles and `i` infectives left.
    f = zeros(k_max + 1, n, n + 1)
    for k in 0:k_max
        for s in 0:(n - 1)
            f[k + 1, s + 1, 1] = k == 0 ? 1.0 : 0.0   # no infectives: nothing follows
            for i in 1:(n - s)
                acc = γ * f[k + 1, s + 1, i]                       # a removal
                s > 0 && (acc += β * s * f[k + 1, s, i + 2])       # an infection
                k > 0 && (acc += global_rate * f[k, s + 1, i + 1]) # a community contact
                f[k + 1, s + 1, i + 1] = acc / (β * s + γ + global_rate)
            end
        end
    end
    return [f[k + 1, n, 2] for k in 0:k_max]   # seeded with one case: s = n-1, i = 1
end

# ── The within-household epidemic, simulated ─────────────────────────

# Total community-infectious person-time of each household of `sample`, a
# household process simulated under the model's own layers. The households are
# independent, so one run of the model's simulator gives them all.
function _simulated_person_time(
        spec::ModelSpec, sample::HouseholdProcess,
        rng::AbstractRNG
    )
    process = spec.process
    sample_spec = ModelSpec(
        sample;
        progression = spec.progression, interventions = spec.interventions,
        attributes = spec.attributes, observation = spec.observation,
        recorder = spec.recorder
    )
    state = simulate(sample_spec; rng)
    validate_removal_gap_keys(state, sample_spec)

    from = something(process.from, infectious_from(spec.progression))
    # The window the simulator's `from`/`until` shorthand stands for, so the
    # likelihood closes each case's window as the simulator does.
    window = RouteWindow(
        :transmission; from, until = something(process.until, ()),
        kernel = nothing
    )
    # A removal that lapses, such as a finite-duration isolation or quarantine,
    # does not close the window (see `infectious_removal_time`); the fraction
    # of transmission it blocks comes out of the exposure here instead,
    # through the same stretches the intervention recorded.
    gap_fractions = _removal_gap_fractions(spec.interventions)
    person_time = zeros(length(sample.members))
    for (i, ind) in enumerate(individuals(state))
        is_infected(ind) || continue
        opened = window_open(ind, window)
        closed = window_close(ind, window, spec.interventions)
        # A case that never becomes infectious, or is removed before it does (a
        # recovery or isolation during a latent period), makes no contacts.
        (isfinite(opened) && closed > opened) || continue
        isfinite(closed) || throw(
            ArgumentError(
                "a case's infectious window has no finite length, so a household infects " *
                    "unboundedly many others; give the progression a terminal transition " *
                    "listed in the process's `until` states, reached by every case"
            )
        )
        removed = _removal_gap_duration(ind, gap_fractions, opened, closed)
        person_time[ind.state[:household]] += closed - opened - min(removed, closed - opened)
    end
    return person_time
end

# The keys the model's interventions record removal stretches under, paired
# with the fraction of transmission each stretch blocks (1 unless the
# intervention is leaky, such as `Isolation` with `post_isolation_transmission
# > 0`). Two components that write the same key merge their stretches into
# one before this ever reads them (see `record_removal!`), so a second
# component naming a key already seen contributes no fraction of its own.
# If its fraction differs from the first, the two can no longer be
# reconciled, because nothing records which part of the merged stretch
# belongs to which component.
function _removal_gap_fractions(interventions)
    pairs = Pair{Symbol, Float64}[]
    for component in interventions
        frac = removal_block_probability(component)
        for key in removal_gap_host_times(component)
            i = findfirst(p -> p.first == key, pairs)
            if i === nothing
                push!(pairs, key => frac)
            elseif pairs[i].second != frac
                throw(
                    ArgumentError(
                        "two interventions record removal stretches under the same key " *
                            "$(repr(key)) with different `removal_block_probability`s " *
                            "($(pairs[i].second) and $frac); `household_offspring` cannot " *
                            "tell apart whose stretch is whose once they are merged. Give " *
                            "them distinct `removal_gap_host_times` keys instead"
                    )
                )
            end
        end
    end
    return pairs
end

# How much of `ind`'s community-infectious window its recorded removals take
# out. Keys sharing a fraction have their stretches merged into a union
# first, the way `layer_host_times` merges removal keys for the likelihood:
# `ContactTracing`'s `Quarantine` always records its own key and, through
# `set_isolated!`, the identical stretch under the default key too, so
# summing the two keys' durations apart would count that stretch twice. Two
# groups at different fractions, such as a leaky isolation layered under a
# full-block quarantine (see `reset!`'s handling of that layering), can still
# overlap in time. The groups' own durations are then not simply additive: a
# moment covered by both combines them the way independent competing risks
# combine, staying unblocked with probability equal to the product of each
# group's own unblocked fraction.
function _removal_gap_duration(ind, gap_fractions, opened::Float64, closed::Float64)
    groups = Tuple{Float64, Vector{Tuple{Float64, Float64}}}[]
    for frac in unique(last.(gap_fractions))
        keys = (key for (key, f) in gap_fractions if f == frac)
        stretches = reduce(vcat, (removal_stretches(ind, key) for key in keys))
        push!(groups, (frac, merge_stretches(stretches)))
    end
    return _combined_removed_duration(groups, opened, closed)
end

# The window's community-infectious time every group's stretches take out at
# once, swept between the breakpoints any stretch starts or ends at, clipped
# to the window. Between two consecutive breakpoints the groups covering that
# stretch do not change, so the fraction blocked there is fixed and the
# elapsed time can be weighted by it directly.
function _combined_removed_duration(groups, opened::Float64, closed::Float64)
    breakpoints = Float64[opened, closed]
    for (_, stretches) in groups, (start, release) in stretches
        push!(breakpoints, clamp(start, opened, closed))
        push!(breakpoints, clamp(release, opened, closed))
    end
    sort!(unique!(breakpoints))
    total = 0.0
    for i in eachindex(breakpoints)[1:(end - 1)]
        lo, hi = breakpoints[i], breakpoints[i + 1]
        hi > lo || continue
        mid = (lo + hi) / 2
        unblocked = 1.0
        for (frac, stretches) in groups
            _covers(stretches, mid) && (unblocked *= 1.0 - frac)
        end
        total += (hi - lo) * (1.0 - unblocked)
    end
    return total
end

_covers(stretches, t) = any(((start, release),) -> start <= t < release, stretches)

# The offspring law of a sample of households with the given total
# community-infectious person-times: a Poisson count per household, averaged
# over the sample.
function _compound_poisson_pmf(
        person_time::Vector{Float64}, global_rate::Real,
        tol::Float64, max_offspring::Int
    )
    k_max = min(
        quantile(Poisson(global_rate * maximum(person_time)), 1 - tol) + 1,
        max_offspring
    )
    p = zeros(k_max + 1)
    for a in person_time
        d = Poisson(global_rate * a)
        for k in 0:k_max
            p[k + 1] += pdf(d, k)
        end
    end
    return p ./ length(person_time)
end

# ── The within-household final size ──────────────────────────────────

"""
    household_final_size(size, kernel, window; n_initial = 1)

The final-size distribution of the epidemic within a single household of `size`
members: how many of them are ultimately infected, counting the
`n_initial` it starts with.

`kernel` is the within-household contact-interval distribution, the time from
a case becoming infectious to it making infectious contact with a given
household-mate, as in [`HouseholdProcess`](@ref). `window` is the length of a
case's infectious period, a distribution or a fixed number. Contact happens only
if it falls inside the window, and contact with someone already infected is
wasted.

The distribution comes from Ball's (1986) triangular recursion, which is exact
for any kernel and window. It runs on the probability that a specified set of
`m` susceptibles all escape one case, `E[S(L)ᵐ]` for a window length `L` and a
kernel survival function `S`: contacts from one case are independent given its
window, so this one quantity is all the final size needs from the kernel.

The recursion subtracts terms far larger than the probabilities they leave, so
in a large household with weak transmission it can lose accuracy, sooner for a
random window (whose escape probabilities are integrated numerically) than for a
fixed one; the function then throws.

# Examples

```julia
using EpiBranch, Distributions

# a household of four, exponential contact intervals, a fixed six-day window
d = household_final_size(4, Exponential(8.0), 6.0)
mean(d)     # mean number infected, the index case included
pdf(d, 4)   # probability the whole household is infected
```
"""
function household_final_size(
        size::Integer, kernel, window;
        n_initial::Integer = 1
    )
    return _household_final_size(Val(true), size, kernel, window, n_initial)
end

# `Val(false)` leaves out the extended-precision fallback, so that the function
# compiles under `juliac --trim`, whose precision setting is not resolved at
# compile time (see `_final_size_extended`). A household that needs the fallback
# then throws, as one that loses accuracy even with it does.
function _household_final_size(
        extended::Val, size::Integer, kernel, window, n_initial::Integer
    )
    size >= 1 || throw(ArgumentError("household size must be ≥ 1, got $size"))
    1 <= n_initial <= size || throw(
        ArgumentError(
            "n_initial must be between 1 and the household size, got $n_initial"
        )
    )
    law = _final_size_law(size, kernel, window, n_initial, extended)
    law === nothing && throw(
        ErrorException(
            "the final-size recursion lost accuracy for a household of $size, " *
                "because it subtracts terms far larger than the probabilities they leave"
        )
    )
    return law
end

# The final-size law, or `nothing` when the recursion cannot compute it accurately.
function _final_size_law(
        size::Integer, kernel, window, n_initial::Integer, extended::Val = Val(true)
    )
    p = _final_size_pmf(size - n_initial, n_initial, kernel, window, extended)
    p === nothing && return nothing
    return DiscreteNonParametric(collect(n_initial:size), p ./ sum(p))
end

# Ball's recursion for the number of the `n` initial susceptibles ultimately
# infected, with `a` initial infectives. For each `j`, the expected number of
# ways to pick `j` susceptibles of whom a given `n - j` all escape every case
# gives one equation; the system is triangular, so each `P[j]` follows from the
# ones before it. `nothing` when rounding spoils the result.
function _final_size_pmf(n::Int, a::Int, kernel, window, extended::Val = Val(true))
    n == 0 && return [1.0]
    p = _final_size_recursion(Float64, kernel, window, n, a)
    _is_accurate(p) && return max.(p, 0.0)
    p = _final_size_extended(extended, kernel, window, n, a)
    p === nothing && return nothing
    return _is_accurate(p) ? max.(p, 0.0) : nothing
end

# The recursion subtracts terms far larger than the probabilities they
# leave, which in Float64 fails for households of a few dozen when escape
# probabilities are close to 1. A binomial coefficient costs at most `n`
# bits, so extended precision with a margin of a few bits per member
# recovers them, except for a window integrated by quadrature, whose
# tolerance already limits the accuracy of its escape probabilities.
function _final_size_extended(::Val{true}, kernel, window, n::Int, a::Int)
    return setprecision(BigFloat, 64 + 4n) do
        Float64.(_final_size_recursion(BigFloat, kernel, window, n, a))
    end
end
_final_size_extended(::Val{false}, kernel, window, n::Int, a::Int) = nothing

# Rounding can leave a probability a hair below zero; anything worse is a real
# loss of accuracy.
_is_accurate(p) = all(>=(-1.0e-8), p)

# The recursion in number type `T`. Each equation is multiplied through by
# `ψ^(j + a)`, because dividing by a power of a small escape probability
# underflows to zero when transmission is strong. The coefficients are floating
# point: integer ones overflow from a household of 68.
function _final_size_recursion(
        T::Type{<:AbstractFloat}, kernel, window, n::Int,
        a::Int
    )
    p = zeros(T, n + 1)
    for j in 0:n
        ψj = _escape(T, kernel, window, n - j)
        p[j + 1] = binomial(T(n), j) * ψj^(j + a) -
            sum(
            binomial(T(n - k), j - k) * p[k + 1] * ψj^(j - k)
                for k in 0:(j - 1); init = zero(T)
        )
    end
    return p
end

# The probability that a specified set of susceptibles, with combined
# infectiousness and susceptibility `m`, all escape one case: its contacts
# with them are independent given its infectious window, so each escapes with
# the kernel's survival at the window length and the set escapes with the
# `m`-th power, averaged over the window. `m` is a plain count (an integer)
# for `household_final_size`'s exchangeable members, and the product of one
# person's infectiousness and another's susceptibility for
# `HouseholdFinalStatuses`'s single pair; either way the power is taken in `T`:
# the recursion amplifies any inconsistency between the escape probabilities
# of different set sizes, and rounding each power separately in Float64 would
# undo the extended precision.
_escape(T::Type, kernel, window::Real, m::Real) = T(ccdf(kernel, window))^m
function _escape(T::Type, kernel, window::UnivariateDistribution, m::Real)
    m == 0 && return one(T)
    # Integrating over the window's quantiles keeps the range bounded whatever
    # the window distribution is. The tolerance is as tight as Float64 allows,
    # because the recursion amplifies the quadrature error.
    return T(
        first(
            quadgk(
                u -> ccdf(kernel, quantile(window, u))^m, 0.0, 1.0;
                rtol = 1.0e-15, atol = 0.0
            )
        )
    )
end
# Both exponential, the escape probability is the window's Laplace transform at
# `m` times the kernel's rate.
function _escape(T::Type, kernel::Exponential, window::Exponential, m::Real)
    return T(rate(window)) / (T(rate(window)) + m * T(rate(kernel)))
end

# Mean total community-infectious person-time of a household of `n` members
# seeded with one case. A case's own infectious window does not bear on whether
# it was infected, only the windows of the others do, so the mean total is the
# mean final size times the mean window. `nothing` when the model gives no window
# law to average over, or the final-size recursion cannot give the mean
# accurately; the mean is then taken from the simulated households.
function _mean_person_time(
        n::Int, kernel::UnivariateDistribution,
        window::Union{Real, UnivariateDistribution}
    )
    law = _final_size_law(n, kernel, window, 1)
    return law === nothing ? nothing : mean(law) * mean(window)
end
_mean_person_time(::Int, kernel, window) = nothing

# ── The infectious window as a single delay ──────────────────────────

# The law of a case's infectious-window length, when the composed model makes it
# one delay of the progression, and `nothing` when it does not. Interventions
# cut the window at a time that depends on the rest of the case's timeline, and
# a window closed by several transitions is a minimum of delays, so neither has
# a window law to read off; both are simulated instead.
function _window_length_law(spec::ModelSpec{<:HouseholdProcess})
    isempty(spec.interventions) || return nothing
    # Only a `Transition` names the state it writes; any other element may write
    # a `<state>_time` key that opens or closes the window unseen here.
    all(t -> t isa Transition, spec.progression) || return nothing
    from = something(spec.process.from, infectious_from(spec.progression))
    closers = filter(t -> _enters(t, spec.process.until), spec.progression)
    length(closers) == 1 || return nothing
    closer = closers[1]
    closer.from === from || return nothing
    # The final-size recursion and the mean both give every infected case the
    # window, which holds only if every case reaches the state that opens it.
    _reached_by_every_case(from, spec.progression) || return nothing
    # A probability gate leaves the window open for the cases that fail it.
    (closer.probability isa Real && closer.probability == 1) || return nothing
    (closer.delay isa UnivariateDistribution || closer.delay isa Real) || return nothing
    return closer.delay
end

# Whether every case reaches `state`: it is the infection itself, or the target
# of exactly one ungated transition out of a state every case reaches.
function _reached_by_every_case(state::Symbol, progression, depth::Int = 0)
    state === :infection && return true
    depth > length(progression) && return false
    into = filter(t -> _enters(t, (state,)), progression)
    length(into) == 1 || return false
    t = into[1]
    (t.probability isa Real && t.probability == 1) || return false
    t.from isa Symbol || return false
    return _reached_by_every_case(t.from, progression, depth + 1)
end

# Whether `transition` moves a case into one of `states`.
function _enters(transition, states::Tuple)
    return any(in(states), produced_states(transition))
end
