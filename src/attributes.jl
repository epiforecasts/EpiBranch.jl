# ── Attributes function constructors ─────────────────────────────────

"""
    clinical_presentation(; incubation_period, prob_asymptomatic = 0.0)

Give each case an incubation period and a symptom onset time, and decide whether it is asymptomatic.
Pass the result as `attributes` to [`ModelSpec`](@ref).

- `incubation_period`: distribution of the time from infection to symptom
  onset, in days. Every case gets a draw from it, asymptomatic or not
  (`:incubation_period`), and a symptomatic case's onset time is its infection
  time plus that draw. Give a distribution or a function of the random number
  generator and the individual, `(rng, ind) -> value`, to let the draw depend
  on a trait. `:asymptomatic` is set before the draw, which lets the function
  give asymptomatic cases their own timing. Closed forms that read the
  incubation period directly accept a distribution but not a function.
- `prob_asymptomatic`: probability that a case never develops symptoms
  (default 0). Asymptomatic cases have no onset time (`NaN`), but keep their incubation
  period, the time onset would have happened, which
  [`incubation_linked_generation_time`](@ref) and an
  [`Infectiousness`](@ref) window with `from = :onset` use. Give a number,
  a distribution (one probability drawn per case) or a function of the random
  number generator and the individual, `(rng, ind) -> probability`, for
  example to make it depend on age.

[`Isolation`](@ref) needs these onset times, and [`linelist`](@ref) reports
them as `date_onset`.

An asymptomatic case transmits exactly as a symptomatic one does, because this
function takes no relative infectiousness. To make asymptomatic
cases less (or more) infectious, list [`transmission_traits`](@ref) after it
with an `infectiousness` that reads `ind.state[:asymptomatic]`.
Use `transmission_traits` for traits known when the case is created (age, sex,
whether the case is asymptomatic), because it draws its factor then. A change
during the infection, such as tracing or quarantine, needs an intervention.
The tutorial "Making cases more or less infectious" compares the options.
Other links between symptoms and
infectiousness (more contacts, a shorter infectious period, a within-host
trajectory that drives onset) are written by the user; the asymptomatic-cases
tutorial shows each. A builder that replaces this one sets `:asymptomatic` and
`:incubation_period` (the time onset happens, or would have happened for an
asymptomatic case), from which the onset time follows.

# Examples

Symptomatic-only with a log-normal incubation period:

```julia
attributes = clinical_presentation(incubation_period = LogNormal(1.6, 0.5))
```

With 30% asymptomatic:

```julia
attributes = clinical_presentation(
    incubation_period = LogNormal(1.6, 0.5),
    prob_asymptomatic = 0.3,
)
```

Per-individual asymptomatic probability drawn from a Beta:

```julia
attributes = clinical_presentation(
    incubation_period = LogNormal(1.6, 0.5),
    prob_asymptomatic = Beta(2, 8),
)
```

Age-conditional (children much more likely to be asymptomatic; list
after `demographics` so `:age` is set first):

```julia
attributes = [
    demographics(age_distribution = Uniform(0, 90)),
    clinical_presentation(
        incubation_period = LogNormal(1.6, 0.5),
        prob_asymptomatic = (rng, ind) -> ind.state[:age] < 18 ? 0.6 : 0.2,
    ),
]
```

Asymptomatic cases that are half as infectious as symptomatic ones (list
`transmission_traits` after `clinical_presentation` so `:asymptomatic` is set
first):

```julia
attributes = [
    clinical_presentation(
        incubation_period = LogNormal(1.6, 0.5),
        prob_asymptomatic = 0.3,
    ),
    transmission_traits(
        infectiousness = (rng, ind) -> ind.state[:asymptomatic] ? 0.5 : 1.0,
    ),
]
```

Asymptomatic cases with their own incubation period, here a shorter one
(`:asymptomatic` is already set when the function runs):

```julia
attributes = clinical_presentation(
    incubation_period = (rng, ind) -> rand(
        rng, ind.state[:asymptomatic] ? LogNormal(1.2, 0.5) : LogNormal(1.6, 0.5)
    ),
    prob_asymptomatic = 0.3,
)
```

See also [`demographics`](@ref), [`transmission_traits`](@ref).
"""
function clinical_presentation(;
        incubation_period,
        prob_asymptomatic = 0.0
    )
    return ClinicalPresentation(incubation_period, prob_asymptomatic)
end

struct ClinicalPresentation{D, P}
    incubation_period::D
    prob_asymptomatic::P
end

function onset_law(c::ClinicalPresentation)
    return (incubation_period = c.incubation_period, prob_asymptomatic = c.prob_asymptomatic)
end

function (clinical::ClinicalPresentation)(rng, ind)
    rng = stream(rng, ind.id, :clinical_presentation)
    pa = sample_value(clinical.prob_asymptomatic, rng, ind)
    # A case already marked symptomatic (it has a listed onset) stays
    # symptomatic for the builders that read the flag later.
    is_asymp = _draw_below(rng, pa) & !(get(ind.state, :asymptomatic, true) === false)
    ind.state[:asymptomatic] = is_asymp
    ind.state[:incubation_period] = _sample_time(clinical.incubation_period, rng, ind)
    return _set_onset_from_incubation!(ind)
end

"""
    _set_onset_from_incubation!(ind)

Set `:onset_time` to `infection_time + :incubation_period` from the
stored host incubation period. Asymptomatic individuals get a `NaN`
onset, and so does an infection aborted before onset, which never reaches
it; their incubation period stays recorded, as the time onset would have
happened. Applies when `:incubation_period` is present on the individual.
"""
function _set_onset_from_incubation!(ind::Individual)
    haskey(ind.state, :incubation_period) || return nothing
    inc = _state_real(ind.state, :incubation_period, NaN)
    ind.state[:onset_time] = isnan(inc) || get(ind.state, :asymptomatic, false)::Bool ||
        _infection_aborted(ind) || _symptoms_prevented(ind) ? NaN :
        ind.infection_time + inc
    return nothing
end

"""
    demographics(; age_distribution=NoAgeDistribution(), age_range=(0, 90), prob_female=0.5)

Give each person an age (`:age`, whole years) and a sex (`:sex`, `:female`
or `:male`). Pass the result as `attributes` to [`ModelSpec`](@ref); list it
before any population characteristic that reads the age.

- `age_distribution`: distribution of ages. Draws are rounded down and kept
  within `age_range`. If it is left out, ages are drawn uniformly from
  `age_range`.
- `age_range`: youngest and oldest age as a tuple (default `(0, 90)`).
- `prob_female`: probability that a person is female (default 0.5). A number, a
  `Distribution` or an `(rng, ind)` function, drawn once per person.

# Examples
```julia
attributes = demographics(age_distribution = Gamma(4.0, 9.0), prob_female = 0.52)

# age-dependent asymptomatic fraction
attributes = [
    demographics(age_range = (0, 85)),
    clinical_presentation(
        incubation_period = LogNormal(1.6, 0.5),
        prob_asymptomatic = (rng, ind) -> ind.state[:age] < 18 ? 0.6 : 0.2,
    ),
]
```
"""
function demographics(;
        age_distribution::Union{Distribution, NoAgeDistribution} = NoAgeDistribution(),
        age_range::Tuple{Int, Int} = (0, 90),
        prob_female = 0.5
    )
    return Demographics(
        age_distribution, age_range, prob_female isa Real ? float(prob_female) : prob_female
    )
end

"""
    age_bands(edges, proportions)
    age_bands(df; lower = :lower, upper = :upper, proportion = :proportion)

Build an age distribution from age bands and the share of the population in
each, the form census tables come in. The result is a `MixtureModel` of
`Uniform` distributions, one per band, weighted by `proportions`. Pass it as
the `age_distribution` of [`demographics`](@ref).

`edges` are the band boundaries in years, increasing, with one more entry than
`proportions`: `[0, 5, 18, 65, 90]` gives the four bands 0 to 5, 5 to 18, 18
to 65 and 65 to 90. Every band needs a finite upper edge: give an open-ended
band such as "65+" the oldest age to use. `demographics` rounds ages down, which
gives ages 0 to 4 for the band from 0 to 5. `proportions` need not sum to one;
they are rescaled.

The table method takes the band edges from the columns `lower` and `upper`,
and the shares from `proportion`. Bands must be listed in order and be
contiguous, each starting where the one before ends.

# Examples
```julia
ages = age_bands([0, 5, 18, 65, 90], [0.06, 0.16, 0.60, 0.18])
attributes = demographics(age_distribution = ages, age_range = (0, 89))

df = DataFrame(lower = [0, 5, 18], upper = [5, 18, 90], proportion = [0.1, 0.2, 0.7])
ages = age_bands(df)
```
"""
function age_bands(edges::AbstractVector{<:Real}, proportions::AbstractVector{<:Real})
    n = length(proportions)
    n >= 1 || throw(ArgumentError("proportions needs at least one band"))
    length(edges) == n + 1 || throw(
        ArgumentError(
            "edges has $(length(edges)) entries for $n proportions; " *
                "expected $(n + 1), one more than the number of bands"
        )
    )
    all(isfinite, edges) || throw(ArgumentError("edges must all be finite"))
    all(diff(edges) .> 0) || throw(ArgumentError("edges must be strictly increasing"))
    all(isfinite, proportions) && all(>=(0), proportions) || throw(
        ArgumentError("proportions must be finite and non-negative")
    )
    total = sum(proportions)
    total > 0 || throw(ArgumentError("proportions must not all be zero"))
    bands = [Uniform(float(edges[i]), float(edges[i + 1])) for i in 1:n]
    return MixtureModel(bands, Categorical(float.(proportions) ./ total))
end

function age_bands(
        df::AbstractDataFrame; lower::Symbol = :lower, upper::Symbol = :upper,
        proportion::Symbol = :proportion
    )
    for c in (lower, upper, proportion)
        hasproperty(df, c) || throw(ArgumentError("the table has no column :$c"))
    end
    nrow(df) >= 1 || throw(ArgumentError("the table has no rows"))
    lo = df[!, lower]
    hi = df[!, upper]
    (any(ismissing, lo) || any(ismissing, hi) || any(ismissing, df[!, proportion])) &&
        throw(ArgumentError("the table has missing values"))
    all(lo[2:end] .== hi[1:(end - 1)]) || throw(
        ArgumentError("bands must be contiguous: each `$lower` must equal the previous `$upper`")
    )
    return age_bands(vcat(lo[1], hi), collect(df[!, proportion]))
end

"""Callable population characteristic `demographics` returns. Has a type,
rather than being a bare closure, so [`EpiBranch.offspring_law_unchanged`](@ref)
can recognise it as leaving the offspring law unchanged."""
struct Demographics{D, F}
    age_distribution::D
    age_range::Tuple{Int, Int}
    prob_female::F
end

function (d::Demographics)(rng, ind)
    rng = stream(rng, ind.id, :demographics)
    ind.state[:age] = _sample_age(rng, d.age_distribution, d.age_range)
    return ind.state[:sex] = rand(rng) < sample_value(d.prob_female, rng, ind) ? :female : :male
end

_sample_age(rng, ::NoAgeDistribution, age_range) = rand(rng, age_range[1]:age_range[2])
function _sample_age(rng, dist::Distribution, age_range)
    return clamp(floor(Int, rand(rng, dist)), age_range...)
end

"""
    groups(n_groups::Integer; key::Symbol = :group)

Assign each person at random to one of `n_groups` equally likely groups,
numbered `1` to `n_groups` and recorded under `key` (default `:group`). A
group can stand for a community, a health area or a household; it is what
[`GroupVaccination`](@ref) and [`group_attribute`](@ref) work on.

Groups are assigned independently of who infected whom, so transmission does
not cluster within them. To make it cluster, use a multi-type
[`BranchingProcess`](@ref) with one type per group and a next-generation
matrix with most transmission within types, and use the type itself as the
group in `GroupVaccination(...; group_key = :type)`. [`group_attribute`](@ref)
and [`vaccine_acceptance`](@ref) can group by `:type` too, because a person's
type is set before their population characteristics are drawn.

# Examples

Twenty equally likely communities:

```julia
attributes = groups(20)
```

A named unit, for a builder that also sets other fields:

```julia
attributes = [groups(10; key = :household), clinical_presentation(...)]
```

See also [`GroupVaccination`](@ref), [`vaccine_acceptance`](@ref).
"""
function groups(n_groups::Integer; key::Symbol = :group)
    n_groups >= 1 || throw(ArgumentError("n_groups must be at least 1, got $n_groups"))
    return Groups(n_groups, key)
end

"""Callable population characteristic `groups` returns. Has a type, rather
than being a bare closure, so [`EpiBranch.offspring_law_unchanged`](@ref) can
recognise it as leaving the offspring law unchanged."""
struct Groups
    n_groups::Int
    key::Symbol
end

function (g::Groups)(rng, ind)
    return ind.state[g.key] = rand(stream(rng, ind.id, :groups), 1:g.n_groups)
end

"""
    transmission_traits(; susceptibility = 1.0, infectiousness = 1.0)

Give each person a susceptibility and an infectiousness. Pass the result as
`attributes` to [`ModelSpec`](@ref).

- `susceptibility`: probability that an exposed person is infected.
- `infectiousness`: probability that each contact the person makes once
  infected leads to infection, so 0.5 halves the number they infect.

The factor is drawn once, when the case is created, and cannot depend on
anything that happens later. To reduce transmission from the time of an event
such as tracing or isolation, use an intervention (its
[`transmission_risks`](@ref EpiBranch.transmission_risks) and
[`competing_risk`](@ref EpiBranch.competing_risk)); to limit transmission to
certain disease states, use the `from` and `until` of an
[`Infectiousness`](@ref) window. The tutorial "Making cases more or less
infectious" compares the options.

Both default to 1 (no change). In the continuous-time models
([`HomogeneousProcess`](@ref), [`MixingProcess`](@ref), network and household
models) both instead
multiply the rate of transmission, which lowers the chance of infection only
over an infectious period of limited length.

Each argument can be a number given to everyone, a distribution drawn once
per person, or a function of the random number generator and the individual,
`(rng, ind) -> value`, for example to make it depend on age (list
[`demographics`](@ref) first so the age is set).

# Examples

Constant per-contact infection probability:

```julia
attributes = transmission_traits(susceptibility = 0.3)
```

Per-individual heterogeneity:

```julia
attributes = transmission_traits(
    susceptibility = Beta(2, 5),
    infectiousness = Beta(8, 2),
)
```

Age-conditional susceptibility (list after `demographics` so `:age` is
set first):

```julia
attributes = [
    demographics(age_distribution = Uniform(0, 90)),
    transmission_traits(
        susceptibility = (rng, ind) -> ind.state[:age] >= 65 ? 0.8 : 0.3,
    ),
]
```

For rules this function does not cover, an `attributes` entry can set the
fields directly, as in `(rng, ind) -> (ind.susceptibility = ...)`. Such a
closure sends `loglikelihood(::ChainSizes, model)` and `chain_size_distribution`
to simulation rather than their analytical path, because
[`EpiBranch.offspring_law_unchanged`](@ref) cannot tell what a bare function does; wrap it in its own callable type with a
method on that trait to get the analytical path back.

See also [`clinical_presentation`](@ref), [`demographics`](@ref).
"""
function transmission_traits(;
        susceptibility = 1.0,
        infectiousness = 1.0
    )
    return TransmissionTraits(
        susceptibility, infectiousness,
        _trait_sampler(susceptibility), _trait_sampler(infectiousness)
    )
end

"""Callable population characteristic `transmission_traits` returns. Keeps
the original `susceptibility`/`infectiousness` arguments alongside the
samplers built from them, so [`EpiBranch.offspring_law_unchanged`](@ref) can
tell a neutral value (the default `1.0`) from one that thins transmission."""
struct TransmissionTraits{S, I, SF, IF}
    susceptibility::S
    infectiousness::I
    sus_sampler::SF
    inf_sampler::IF
end

function (traits::TransmissionTraits)(rng, ind)
    ind.susceptibility = traits.sus_sampler(stream(rng, ind.id, :susceptibility), ind)
    return ind.infectiousness = traits.inf_sampler(stream(rng, ind.id, :infectiousness), ind)
end

# Neutral only for a bare `1`; a distribution or function might also always
# give 1, but that can't be told without drawing from it, so it counts as a
# change, conservatively.
_trait_is_neutral(x::Real) = isone(x)
_trait_is_neutral(x) = false
function offspring_law_unchanged(t::TransmissionTraits)
    return _trait_is_neutral(t.susceptibility) && _trait_is_neutral(t.infectiousness)
end

_trait_sampler(x) = (rng, ind) -> sample_value(x, rng, ind)

"""
    group_attribute(key::Symbol; value, group_key = :group)

Give every member of a group the same value of a population
characteristic `key`, drawn once per group, such as a household's reporting
probability or a community's acceptance of vaccination. The value lasts for
the whole outbreak.

`value` can be a number, a distribution or a function of the random number
generator and the individual, `(rng, ind) -> value`; a function is called for
the first member created in each group. The value can have any type, such as
a `Symbol` for a category. List [`groups`](@ref), or another
entry that sets `group_key`, earlier in `attributes`; a person without it
raises an error. Each simulation draws its own group values, so the same
`group_attribute` can be reused across simulations.

For example, share a reporting probability within each household:

```julia
attributes = [groups(50; key = :household),
    group_attribute(:reporting_probability; value = Beta(6, 4),
        group_key = :household)]
progression = [Reporting(
    delay = Exponential(2.0),
    probability = (rng, ind) -> ind.state[:reporting_probability])]
```

[`vaccine_acceptance`](@ref) is a convenience constructor for this operation.
"""
function group_attribute(key::Symbol; value, group_key::Symbol = :group)
    return GroupAttribute(key, group_key, value, Dict{Any, Any}())
end

"""
    vaccine_acceptance(; propensity, group_key = :group, key = :vaccine_acceptance)

Give each group a probability of accepting vaccination, shared by all its
members, recorded under `key` (default `:vaccine_acceptance`). Acceptance
tends to cluster by household or community, and the contacts who avoid
tracing are often the ones who decline a dose. The group is whatever the
person has under `group_key` (default `:group`, as set by [`groups`](@ref)),
so refusal clusters in the same unit [`GroupVaccination`](@ref) vaccinates.
List the entry that sets `group_key` before this one; a person without it
raises an error.

Use the value as a vaccination's `coverage` with a function such as
`coverage = (rng, ind) -> ind.state[:vaccine_acceptance]`.

`propensity` is a number, a distribution or a function
`(rng, ind) -> probability`, drawn once per group when its first member is
created. Each member then accepts or declines at random with that
probability. With a single number every group has the same probability, which
is the same as no grouping. With a distribution, the average coverage is the
same but coverage varies more between groups, some mostly vaccinated and
others mostly not. For a whole group to accept or decline together, use a
propensity of exactly 0 or 1, such as
`(rng, ind) -> Float64(rand(rng, Bernoulli(p)))`.

# Examples

Each community's coverage is Beta-distributed around a mean of 60%:

```julia
attributes = [groups(20),
    vaccine_acceptance(propensity = Beta(6, 4))]
gv = GroupVaccination(leaky_efficacy = 0.8,
    coverage = (rng, ind) -> ind.state[:vaccine_acceptance])
```

Households, under a key of their own:

```julia
attributes = [groups(50; key = :household),
    vaccine_acceptance(propensity = Beta(2, 2), group_key = :household)]
```

See also [`groups`](@ref), [`clinical_presentation`](@ref),
[`demographics`](@ref).
"""
function vaccine_acceptance(;
        propensity,
        group_key::Symbol = :group,
        key::Symbol = :vaccine_acceptance
    )
    return group_attribute(key; value = propensity, group_key)
end
