# ── Multi-type analytics ─────────────────────────────────────────────
#
# Threshold and extinction results for a process built from an offspring
# matrix. A type-j parent draws a total count from G_j, either dist_fn(R_j) or
# dist_fn[j], and splits it multinomially with proportions a_ij = M[i, j] / R_j.
# Its vector PGF is therefore f_j(s) = G_j(Σ_i a_ij s_i). This agrees with a
# product of independent per-type PGFs only when G_j is Poisson.

# Total-count law of a type-`j` parent. A sink type (zero column) has no
# offspring, so its law is `Dirac(0)` and `dist_fn`, which may reject R = 0, is
# never called for it.
function _total_count_law(o::MultiTypeOffspring, j::Integer)
    R = o.R_by_type[j]
    return R > 0 ? _type_law(o.dist_fn, R, j) : Dirac(0)
end

_total_count_laws(o::MultiTypeOffspring) = [_total_count_law(o, j) for j in 1:_n_types(o)]

# The same laws with `nothing` for a sink type, whose cases have no offspring.
# `Dirac(0)` beside another family has only an abstract type in common with it,
# which leaves the type of each law unknown to the compiler. `nothing` beside a
# law stays a small union, so each use is resolved when compiled.
# The element type is given up front, because a comprehension would join the
# types of the laws it finds at run time.
function _counted_laws(o::MultiTypeOffspring)
    T = Base.promote_op(_type_law, typeof(o.dist_fn), eltype(o.R_by_type), Int)
    laws = Vector{Union{Nothing, T}}(undef, _n_types(o))
    for j in eachindex(laws)
        laws[j] = o.R_by_type[j] > 0 ? _type_law(o.dist_fn, o.R_by_type[j], j) : nothing
    end
    return laws
end

# Mean of a total-count law. `mean` covers the standard families, but a law built
# on another, such as a truncated Poisson, can have no method for it, and the
# generic fallback iterates the distribution and fails. Sum the series there, as
# `_pgf` does for the same laws.
# The two families with a closed-form mean skip the `try` below, which Mooncake
# cannot differentiate in reverse mode.
_law_mean(d::Union{Poisson, NegativeBinomial}) = mean(d)
_law_mean(::Nothing) = 0.0

function _law_mean(d::DiscreteUnivariateDistribution)
    # `Statistics.mean` accepts any iterable, so asking whether a method applies
    # says nothing; the distribution-specific method either exists or the
    # iterable one is reached and fails.
    try
        return mean(d)
    catch err
        err isa MethodError || rethrow()
    end
    lo, hi = _series_range(d)
    return sum(x * pdf(d, x) for x in lo:hi)
end

# Bounds for a truncated series. A bounded law supplies its upper limit through
# `maximum`. For an unbounded law, use the tail probability to find a count above
# which the remaining mass is negligible. Subtracting individual masses leaves
# a rounding residual of order `eps` times the number of terms; even a few dozen
# terms can exceed the tolerance and exhaust the iteration limit. `quantile` on
# a truncated law clamps to its bounds and throws for an integer law with an
# infinite bound.
function _series_range(
        d::DiscreteUnivariateDistribution, tail::Real = 1.0e-14,
        cap::Int = 1_000_000
    )
    lo = round(Int, minimum(d))
    hi = maximum(d)
    isfinite(hi) && return lo, round(Int, hi)
    x = lo
    while ccdf(d, x) > tail
        x += 1
        if x - lo >= cap
            @warn "The offspring law has more than $tail of its mass above " *
                "$cap counts, so the series stops there and the reproduction " *
                "number and extinction probability are understated." maxlog = 1
            break
        end
    end
    return lo, x
end

# Mean matrix of the process: entry `[i, j]` is the expected number of type-`i`
# offspring of a type-`j` parent. The entries use the means of the total-count
# laws, so the matrix matches what the simulator draws even if the mean of
# `dist_fn(R_j)` differs from the column sum `R_j`.
function _mean_matrix(o::MultiTypeOffspring, laws = _counted_laws(o))
    means = [_law_mean(law) for law in laws]
    # A concrete element type is already the promoted one, and the branch on it
    # is settled when compiled.
    mean_type = isconcretetype(eltype(means)) ? eltype(means) :
        mapreduce(typeof, promote_type, means)
    T = float(promote_type(eltype(o.alloc_probs), mean_type))
    return T[o.alloc_probs[i, j] * means[j] for i in 1:_n_types(o), j in 1:_n_types(o)]
end

# Spectral radius of a non-negative matrix.
# The eigenvalues are left unsorted, since only the largest modulus is needed.
function _spectral_radius(A::AbstractMatrix{<:LinearAlgebra.BlasReal})
    return maximum(abs, eigvals(A; sortby = nothing))
end

# Generic element types (e.g. dual numbers under ForwardDiff) have no `eigvals`,
# so this method uses power iteration on `A + I`. The shift makes the dominant
# eigenvalue of a non-negative matrix the unique one of largest modulus, and the
# unit diagonal keeps every iterate strictly positive, so the iteration converges
# even when `A` is reducible.
#
# The stopping test compares values only. For dual numbers the derivative parts
# of the iterates can therefore still be far from their limits when it passes.
# The method iterates on `A + I` and its transpose together and returns
# the quotient uᵀAv / uᵀv of the right (`v`) and left (`u`) eigenvectors. This
# quotient is stationary in `u` and `v` at the eigenvectors, so once `u` and `v`
# have converged in value its first derivative is uᵀ(dA)v / uᵀv, whatever their
# derivative parts are. Convergence slows as the top two eigenvalues approach
# each other, and the method warns if it stops at `max_iter` before converging,
# since the value and derivative are then unreliable.
# When `u` and `v` are nearly orthogonal, as for a defective dominant
# eigenvalue, the quotient is unstable and the method returns the growth of the
# largest entry of `v` instead.
function _spectral_radius(
        A::AbstractMatrix{<:Real}; tol::Real = 1.0e-12,
        max_iter::Int = 100_000
    )
    n = size(A, 1)
    B = [A[i, j] + (i == j) for i in 1:n, j in 1:n]
    Bt = permutedims(B)
    v = ones(eltype(B), n)
    u = ones(eltype(B), n)
    λ = one(eltype(B))
    converged = false
    for _ in 1:max_iter
        w = B * v
        λ = maximum(w)
        v_new = w ./ λ
        z = Bt * u
        u_new = z ./ maximum(z)
        converged = maximum(abs, v_new .- v) <= tol &&
            maximum(abs, u_new .- u) <= tol
        v, u = v_new, u_new
        converged && break
    end
    converged ||
        @warn "Power iteration for the spectral radius stopped after $max_iter " *
        "iterations without converging, which happens when the two largest " *
        "eigenvalues are nearly equal. Its value and derivative may be " *
        "inaccurate." maxlog = 1
    uv = sum(u .* v)
    uv > sqrt(tol * sum(abs2, u) * sum(abs2, v)) || return λ - 1
    return sum(u .* (A * v)) / uv
end

# Probability generating functions of total-count laws: closed forms for
# Poisson, negative binomial and Dirac, and a truncated series for any other
# discrete distribution.
# Mean `r (1 - p) / p` of a negative binomial from its parameters. `1 - p` is
# the one remaining subtraction, and it is only as accurate as the stored `p`.
_negbin_mean(d::NegativeBinomial) = d.r * (1 - d.p) / d.p
_pgf(d::Poisson, s) = exp(mean(d) * (s - 1))
function _pgf(d::NegativeBinomial, s)
    r = d.r
    # `(p / (1 - (1 - p) s))^r = (1 + R (1 - s) / r)^(-r)`. `log1p` stops a
    # large dispersion from rounding `1 + R (1 - s) / r` to 1.
    return exp(-r * log1p(_negbin_mean(d) * (1 - s) / r))
end
_pgf(f::Function, s) = f(s)
_pgf(d::Dirac, s) = s^d.value
_pgf(::Nothing, s) = one(s)
function _pgf(d::DiscreteUnivariateDistribution, s)
    lo, hi = _series_range(d)
    return sum(pdf(d, x) * s^x for x in lo:hi)
end

"""
    reproduction_number(model)
    reproduction_number(offspring)

Reproduction number implied by the model's offspring distribution: the mean
number of secondary cases per case in a fully susceptible population. It is
not the time-varying reproduction number Rt. Given a model, each of its
interventions changes the offspring distribution first, through
[`EpiBranch.analytic_offspring_effect`](@ref), so the result is the basic
reproduction number only when the model has none; an intervention without
such an effect raises an error. A finite population size, an infectiousness
window with `until`, or [`transmission_traits`](@ref) away from 1 reshapes the
offspring law and also raises an `ArgumentError`, because the offspring mean is
then not the mean number of secondary cases. Simulate instead.

- Single-type model: the mean of the offspring distribution.
- [`ClusterMixed`](@ref) offspring: that mean averaged over the chains'
  mixing distribution.
- Multi-type model built from a next-generation matrix: R*, the largest
  eigenvalue of the mean next-generation matrix, whose `[i, j]` entry is the
  expected number of type-`i` cases infected by one type-`j` case. That is
  the matrix the model draws from, which matches the matrix supplied only if
  each type's offspring distribution takes its column sum as its mean (see
  [`BranchingProcess`](@ref)).

For single-type and multi-type models, an outbreak can grow only if the
reproduction number exceeds 1. The `ClusterMixed` average is not such a
threshold: each chain grows or not according to its own reproduction number,
so chains can take off even when the average is below 1. Use
[`extinction_probability`](@ref) for the probability that transmission dies
out.

When not every type can infect every other, R* above 1 means some group of
types can sustain transmission, but an outbreak started by a type that cannot
reach that group still dies out. [`extinction_probability`](@ref) gives the
probability for each type of index case.

# Examples

```julia
M = [1.5 0.3;
     0.3 1.0]
reproduction_number(BranchingProcess(M, R -> NegBin(R, 0.5), Exponential(5.0)))
reproduction_number(BranchingProcess(NegBin(2.5, 0.16)))  # 2.5
reproduction_number(ClusterMixed(Poisson, Gamma(2.0, 0.6)))  # 1.2
```
"""
reproduction_number(d::DiscreteUnivariateDistribution) = _law_mean(d)
reproduction_number(o::MultiTypeOffspring) = _spectral_radius(_mean_matrix(o))
# Each of the model's interventions applies its `analytic_offspring_effect` to
# the offspring distribution first; an intervention without one throws.
function reproduction_number(model::Union{TransmissionModel, ModelSpec})
    _require_unreshaped_offspring_law(model, "reproduction_number")
    off = _offspring_through_interventions(model, _analytic_offspring(model))
    return reproduction_number(off)
end

"""
    extinction_probability(o::MultiTypeOffspring; n_initial=1, tol=1e-10, max_iter=1000)

Probability that transmission dies out in a multi-type branching process,
one value per type: element `j` is the probability that an outbreak started
by a single type-`j` case dies out. Call it on a model as
`extinction_probability(model)`. `n_initial` must be 1: with several
introductions it is not defined which type each starts in, so larger values
raise an `ArgumentError`.

It is 1 for types whose cases cannot lead, directly or through other types,
to a group of types that sustain transmission among themselves (reproduction
number above 1), and for every type when [`reproduction_number`](@ref) is at
most 1. A warning is given if the calculation has not converged after
`max_iter` iterations, which happens when the reproduction number is close to
1.

!!! note "How it is calculated"
    The result is the smallest solution in `[0, 1]` of
    `q_j = G_j(Σ_i a_ij q_i)`, where `G_j` is the probability generating
    function of the type-`j` total-count law (`dist_fn(R_j)` or `dist_fn[j]`,
    see [`MultiTypeOffspring`](@ref)) and `a_ij = M[i, j] / R_j` is the share
    of a type-`j` case's secondary cases that are of type `i`. The rules above
    assume the number of secondary cases varies between cases; a fixed
    offspring count such as `Dirac(1)` at R = 1 gives chains that never end,
    for which returning 1 is wrong.
"""
function extinction_probability(
        o::MultiTypeOffspring; n_initial::Int = 1, tol::Real = 1.0e-10,
        max_iter::Int = 1000
    )
    n_initial == 1 || throw(
        ArgumentError(
            "n_initial other than 1 is not supported for a multi-type " *
                "offspring distribution: the type of each introduced case is " *
                "not specified."
        )
    )
    n = _n_types(o)
    laws = _counted_laws(o)
    M = _mean_matrix(o, laws)
    T = eltype(M)
    can_grow = _reaches_supercritical_class(M)
    any(can_grow) || return ones(T, n)

    q = T[can_grow[j] ? 0 : 1 for j in 1:n]
    for _ in 1:max_iter
        q_new = _extinction_step(o, laws, can_grow, q, T)
        maximum(abs.(q_new .- q)) < tol && return q_new
        q = q_new
    end
    @warn_unconverged_extinction(max_iter, "the reproduction number")
    return q
end

# One fixed-point step `q_j = G_j(Σ_i a_ij q_i)` for the types that can grow. A
# function of its own, so that the generator inside it does not capture the
# `q` that the caller reassigns, which would box it and leave its type unknown.
function _extinction_step(o::MultiTypeOffspring, laws, can_grow, q, ::Type{T}) where {T}
    n = length(q)
    return T[
        can_grow[j] ?
            _pgf(laws[j], sum(o.alloc_probs[i, j] * q[i] for i in 1:n)) : 1
            for j in 1:n
    ]
end

# Whether each type can lead to a communicating class of types whose mean
# matrix restricted to the class has spectral radius above 1. A type-`j` parent
# has type-`i` offspring when `M[i, j] > 0`. Only such types have extinction
# probability below 1. The comparison allows for rounding: `eigvals` can return
# a critical class's spectral radius as 1 plus a few `eps`, and the fixed-point
# iteration then stalls short of 1. Just above the threshold the true extinction
# probability differs from 1 by the same order as the allowance.
function _reaches_supercritical_class(M::AbstractMatrix)
    n = size(M, 1)
    # reach[i, j]: a type-`j` case has type-`i` descendants (or i == j).
    reach = [i == j || M[i, j] > 0 for i in 1:n, j in 1:n]
    for k in 1:n, j in 1:n, i in 1:n
        reach[i, j] = reach[i, j] || (reach[i, k] && reach[k, j])
    end
    supercritical = falses(n)
    for i in 1:n
        class = [j for j in 1:n if reach[i, j] && reach[j, i]]
        supercritical[i] = i == first(class) ?
            _spectral_radius(M[class, class]) > 1 + sqrt(eps()) :
            supercritical[first(class)]
    end
    return [any(supercritical[i] && reach[i, j] for i in 1:n) for j in 1:n]
end

"""
    emergence_probability(R_wild, R_adapted, mutation_probability; dist_fn=R -> Poisson(R), kwargs...)

Probability that a single introduced case of a pathogen that cannot sustain
transmission (`R_wild` at most 1) starts a major outbreak because it evolves
into a type that can (`R_adapted` above 1), as in Antia et al. (2003) and
`probability_emergence` in the superspreading R package.

The process has two types. Each secondary case of a wild-type case is of the
adapted type with probability `mutation_probability` and of the wild type
otherwise; adapted-type cases only infect adapted-type cases. The result is one
minus the extinction probability of that process, the wild type's entry of
[`extinction_probability`](@ref) on the offspring matrix
`[R_wild * (1 - mutation_probability) 0; R_wild * mutation_probability R_adapted]`.

`dist_fn` is the total-count law, in either form [`MultiTypeOffspring`](@ref)
takes: a function of the type's reproduction number, such as `R -> NegBin(R, 0.5)`
to allow superspreading, or a vector of two laws, wild type first. Further
keywords go to [`extinction_probability`](@ref). To start from an adapted-type
case, use `1 - extinction_probability(R_adapted, k)`.

# Examples

```julia
emergence_probability(0.5, 2.0, 0.1)
emergence_probability(0.5, 2.0, 0.1; dist_fn = R -> NegBin(R, 0.5))
```
"""
function emergence_probability(
        R_wild::Real, R_adapted::Real, mutation_probability::Real;
        dist_fn::F = R -> Poisson(R), kwargs...
    ) where {F}
    R_wild >= 0 || throw(ArgumentError("R_wild must be non-negative"))
    R_adapted > 0 || throw(ArgumentError("R_adapted must be positive"))
    0 <= mutation_probability <= 1 ||
        throw(ArgumentError("mutation_probability must be between 0 and 1"))
    μ = mutation_probability
    M = [R_wild * (1 - μ) zero(R_wild); R_wild * μ R_adapted]
    q = extinction_probability(MultiTypeOffspring(M, dist_fn); kwargs...)
    return 1 - q[1]
end
