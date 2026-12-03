# Fixed-point iteration converges slowly near a reproduction number of 1.
# At R = 1.005, the default 1000 iterations end about 7e-5 from the answer;
# the gap grows as R approaches 1. Warn when `max_iter` is reached to identify
# results that are still unconverged.
#
# A macro gives each iteration its own warning call site and `maxlog` count.
# A shared function would let one
# unconverged multi-type call silence every later single-type one in the session.
# The expansion drops the line numbers of this definition, which attributes its
# code to the call site, where coverage tools look for it.
macro warn_unconverged_extinction(max_iter, cause)
    return esc(
        Base.remove_linenums!(
            quote
                @warn "Fixed-point iteration for the extinction probability stopped " *
                    "after $($max_iter) iterations without converging, which happens " *
                    "when $($cause) is close to 1. The result may be inaccurate; " *
                    "raise `max_iter`." maxlog = 1
            end
        )
    )
end

# Smallest root of `q = ind_control + (1 - ind_control) * G(1 - keep * (1 - q))`
# by fixed-point iteration, where `G` is the generating function of the law and
# `keep` the proportion of secondary cases kept after thinning. Thinning
# rescales the mean of a negative binomial or Poisson law, which lets one
# routine cover every offspring law with a `_pgf` and `_law_mean`. It returns
# the iterate and whether it converged; each public function warns from its
# own call site.
function _contain_fixed_point(
        law; keep::Real = 1.0, ind_control::Real = 0.0,
        tol::Real, max_iter::Int
    )
    q = 0.5
    for _ in 1:max_iter
        g = _pgf(law, 1.0 - keep * (1.0 - q))
        q_new = ind_control + (1.0 - ind_control) * g
        abs(q_new - q) < tol && return (q_new, true)
        q = q_new
    end
    return (q, false)
end

"""
    extinction_probability(R::Real, k::Real; n_initial=1, tol=1e-10, max_iter=1000)

Probability that transmission from `n_initial` independent introduced cases
dies out without a major outbreak (one by default), when each case infects a negative binomial number of others
with mean `R` and dispersion `k` (`NegBin(R, k)`; smaller `k` means more
superspreading). `k = Inf` gives the Poisson limit. It is 1 when `R ≤ 1`.
Interventions are not included; for
those, see [`probability_contain`](@ref) or simulate and use
[`containment_probability`](@ref).

The result is the smallest solution of `q = G(q)`, where `G` is the
probability generating function of the offspring distribution, found by
iteration to tolerance `tol`. For `n_initial` introductions it is raised to
that power, as in [`probability_contain`](@ref). Convergence is slow when `R` is close to 1: a
warning is given if `max_iter` iterations are reached.

# Examples

```julia
extinction_probability(2.5, 0.16)   # strong superspreading: about 0.79
extinction_probability(2.5, 100.0)  # little superspreading: about 0.11
```
"""
function extinction_probability(
        R::Real, k::Real; n_initial::Int = 1, tol::Real = 1.0e-10,
        max_iter::Int = 1000
    )
    _check_n_initial(n_initial)
    R >= 0 || throw(ArgumentError("R must be non-negative, got $R"))
    k > 0 || throw(ArgumentError("k must be positive, got $k"))

    R <= 1.0 && return 1.0
    isinf(k) && return extinction_probability(Poisson(Float64(R)); n_initial, tol, max_iter)

    # Built from `R` and `k` directly, because `p = k / (k + R)` stored in a
    # `NegativeBinomial` rounds `R` away once `k` is far larger than `R`.
    pgf(s) = exp(-k * log1p(R * (1 - s) / k))

    q, converged = _contain_fixed_point(pgf; tol, max_iter)
    converged || @warn_unconverged_extinction(max_iter, "the reproduction number")
    return q^n_initial
end

"""
    extinction_probability(d::Poisson; n_initial=1, tol=1e-10, max_iter=1000)
    extinction_probability(d::NegativeBinomial; n_initial=1, tol=1e-10, max_iter=1000)

Probability that transmission from `n_initial` introduced cases dies out, for a Poisson or negative binomial offspring distribution
`d`, such as `NegBin(2.5, 0.16)`. Computed as for
`extinction_probability(R, k)`.
"""
function extinction_probability(
        d::Poisson; n_initial::Int = 1, tol::Real = 1.0e-10,
        max_iter::Int = 1000
    )
    _check_n_initial(n_initial)
    mean(d) <= 1.0 && return 1.0

    q, converged = _contain_fixed_point(d; tol, max_iter)
    converged || @warn_unconverged_extinction(max_iter, "the reproduction number")
    return q^n_initial
end

function extinction_probability(
        d::NegativeBinomial; n_initial::Int = 1, tol::Real = 1.0e-10,
        max_iter::Int = 1000
    )
    k = d.r
    R = mean(d)
    return extinction_probability(R, k; n_initial, tol, max_iter)
end

"""
    extinction_probability(d::DiscreteUnivariateDistribution; n_initial=1, tol=1e-10, max_iter=1000)

Probability that transmission from `n_initial` introduced cases dies out, for a
discrete offspring law with no dedicated method, such as
`DiscreteNonParametric`. Found by Newton's method on the law's own
probability generating function (`EpiBranch._extinction_at_fixed_law`), the
same iteration [`extinction_probability(o::ClusterMixed)`](@ref) averages
over the mixing distribution.
"""
function extinction_probability(
        d::DiscreteUnivariateDistribution; n_initial::Int = 1,
        tol::Real = 1.0e-10, max_iter::Int = 1000
    )
    _check_n_initial(n_initial)
    d isa ChainSizeLaw && throw(
        ArgumentError(
            "extinction_probability expects an offspring law, the number of " *
                "secondary cases per case, not a chain-size law, the number of " *
                "cases in a whole chain; $(typeof(d)) is already one."
        )
    )
    return _extinction_at_fixed_law(d; tol, max_iter)^n_initial
end

"""
    epidemic_probability(R::Real, k::Real; n_initial=1, kwargs...)

Probability that at least one of `n_initial` introduced cases leads to a major
epidemic, with `NegBin(R, k)` offspring: one minus
[`extinction_probability`](@ref) for the same `n_initial`.
"""
function epidemic_probability(R::Real, k::Real; kwargs...)
    return 1.0 - extinction_probability(R, k; kwargs...)
end

"""
    epidemic_probability(offspring; n_initial=1, kwargs...)
    epidemic_probability(model; n_initial=1, kwargs...)

Probability that at least one of `n_initial` introduced cases leads to a major
epidemic: one minus [`extinction_probability`](@ref), for an offspring distribution or a
model. For a multi-type model there is one value per type of index case, and
`n_initial` must be 1.

Given a model, the observation model is ignored, and a reshaped offspring law
(see [`extinction_probability`](@ref) for a model) raises an error. Each of its
interventions changes the offspring distribution first, through
[`EpiBranch.analytic_offspring_effect`](@ref); an intervention without one
raises an error. For control measures with no such effect, use
[`probability_contain`](@ref), or simulate and use
[`containment_probability`](@ref).
"""
function epidemic_probability(offspring; kwargs...)
    return 1.0 .- extinction_probability(offspring; kwargs...)
end

function _check_n_initial(n_initial)
    n_initial >= 1 || throw(ArgumentError("n_initial must be ≥ 1"))
    return nothing
end

# ── BranchingProcess dispatch ────────────────────────────────────────

"""
    extinction_probability(model::TransmissionModel; kwargs...)
    extinction_probability(spec::ModelSpec; kwargs...)

Probability that transmission from a single introduced case dies out (or from
`n_initial` of them, for a single-type model; a multi-type model accepts only
`n_initial = 1`), from the model's offspring distribution. The observation
model is ignored. If a
finite `population_size`, an `Infectiousness` window with `until`, or
`transmission_traits` away from their neutral values reshape the offspring law,
this throws an `ArgumentError` that points to simulation. For a single-type
model the result is one number; for a multi-type model built from an offspring
matrix it has one value per type of index case.

A `ModelSpec`, or a process that stores its own interventions, has them applied through [`EpiBranch.analytic_offspring_effect`](@ref).
"""
function extinction_probability(model::Union{TransmissionModel, ModelSpec}; kwargs...)
    _require_unreshaped_offspring_law(model, "extinction_probability")
    off = _offspring_through_interventions(model, _analytic_offspring(model))
    return extinction_probability(off; kwargs...)
end

# ── Containment probability (analytical) ─────────────────────────────

"""
    probability_contain(R, k; n_initial=1, ind_control=0.0, pop_control=0.0,
        tol=1e-10, max_iter=1000)

Closed-form probability that an outbreak is contained (dies out), with
`NegBin(R, k)` offspring (Poisson for `k = Inf`), under two simple kinds of control and with several
introductions. It is the closed-form counterpart of the simulation estimate
[`containment_probability`](@ref), and reduces to
[`extinction_probability`](@ref) with no control and one introduction.

- `ind_control`: the probability that each case is controlled individually,
  for example isolated, before it infects anyone.
- `pop_control`: the proportional reduction in R from population-wide
  measures such as social distancing; the effective R is
  `(1 - pop_control) * R`.
- `n_initial`: the number of independent introductions.
- `tol`, `max_iter`: the tolerance of the fixed-point iteration for `q`, and the
  number of iterations after which it stops with a warning.

For one introduction, the containment probability `q` solves

    q = ind_control + (1 - ind_control) * G(q)

where `G` is the probability generating function of the offspring
distribution with the effective R. For `n_initial` introductions it is
`q^n_initial`.

This is a port of `probability_contain` (and the `probability_extinct`
equation it builds on) in the R package superspreading (Lambert et al.,
https://github.com/epiverse-trace/superspreading, MIT).

# Examples

```julia
# isolating half of cases before they transmit, three introductions
probability_contain(2.5, 0.16; ind_control = 0.5, n_initial = 3)
```
"""
function probability_contain(
        R::Real, k::Real;
        n_initial::Int = 1,
        ind_control::Real = 0.0,
        pop_control::Real = 0.0,
        tol::Real = 1.0e-10, max_iter::Int = 1000
    )
    R > 0 || throw(ArgumentError("R must be positive, got $R"))
    k > 0 || throw(ArgumentError("k must be positive, got $k"))
    0.0 <= ind_control <= 1.0 || throw(ArgumentError("ind_control must be in [0, 1]"))
    0.0 <= pop_control <= 1.0 || throw(ArgumentError("pop_control must be in [0, 1]"))
    n_initial >= 1 || throw(ArgumentError("n_initial must be ≥ 1"))

    R_eff = (1.0 - pop_control) * R
    R_eff <= 1.0 && return 1.0
    isinf(k) && return probability_contain(
        Poisson(Float64(R)); n_initial, ind_control, pop_control, tol, max_iter
    )

    # Built from `R_eff` and `k` directly, as in `extinction_probability`.
    pgf(s) = exp(-k * log1p(R_eff * (1 - s) / k))

    q, converged = _contain_fixed_point(pgf; ind_control, tol, max_iter)
    # This iteration's rate at the fixed point is `(1 - ind_control)` times the
    # effective reproduction number, which includes `pop_control`. Convergence
    # slows when this product approaches 1.
    converged || @warn_unconverged_extinction(
        max_iter,
        "the effective reproduction number times one minus `ind_control`"
    )
    return q^n_initial
end

"""
    probability_contain(d::Poisson; n_initial=1, ind_control=0.0, pop_control=0.0,
        tol=1e-10, max_iter=1000)
    probability_contain(d::NegativeBinomial; n_initial=1, ind_control=0.0, pop_control=0.0,
        tol=1e-10, max_iter=1000)

Closed-form containment probability for a Poisson or negative binomial
offspring distribution, with the same keywords as
`probability_contain(R, k)`.
"""
function probability_contain(d::NegativeBinomial; kwargs...)
    return probability_contain(mean(d), d.r; kwargs...)
end

function probability_contain(
        d::Poisson; n_initial::Int = 1,
        ind_control::Real = 0.0, pop_control::Real = 0.0,
        tol::Real = 1.0e-10, max_iter::Int = 1000
    )
    0.0 <= ind_control <= 1.0 || throw(ArgumentError("ind_control must be in [0, 1]"))
    0.0 <= pop_control <= 1.0 || throw(ArgumentError("pop_control must be in [0, 1]"))
    n_initial >= 1 || throw(ArgumentError("n_initial must be ≥ 1"))

    keep = 1.0 - pop_control
    keep * mean(d) <= 1.0 && return 1.0

    q, converged = _contain_fixed_point(d; keep, ind_control, tol, max_iter)
    converged || @warn_unconverged_extinction(
        max_iter,
        "the effective reproduction number times one minus `ind_control`"
    )
    return q^n_initial
end

"""
    probability_contain(model::TransmissionModel; kwargs...)
    probability_contain(spec::ModelSpec; kwargs...)

Closed-form containment probability for a single-type model, from its
offspring distribution, with the same keywords as `probability_contain(R, k)`.
A model whose offspring law is reshaped (a finite `population_size`, an
infectiousness window with `until`, or `transmission_traits` away from their
neutral values) gives an error that points to simulation.

A `ModelSpec`, or a process that stores its own interventions, has them applied through [`EpiBranch.analytic_offspring_effect`](@ref).
"""
function probability_contain(model::Union{TransmissionModel, ModelSpec}; kwargs...)
    off = _unreshaped_single_type_offspring(model, "probability_contain(model)")
    off = _offspring_through_interventions(model, off)
    return probability_contain(off; kwargs...)
end
