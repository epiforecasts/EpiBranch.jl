# C-callable entry points to the closed-form functions. Each returns NaN where
# the Julia function would throw. A function that returns several numbers
# writes them to a buffer the caller provides and returns 0, or -1 where the
# Julia function would throw (the buffer is then filled with NaN).
#
# Families are chosen by an integer code, because a C caller has no
# distribution objects:
#
# - offspring: 0 Poisson(R), 1 negative binomial (R, k), 2 Poisson-lognormal
#   (μ, σ), 3 Poisson-Weibull (shape, scale), 4 Poisson offspring whose rate is
#   gamma distributed between chains (shape, mean). A Poisson code ignores the
#   second parameter.
# - delay (generation time, contact interval, infectious window): 0 exponential
#   (mean), 1 gamma (shape, scale), 2 lognormal (μ, σ), 3 Weibull (shape,
#   scale).
using EpiBranch
using Distributions

function nan_on_error(f)
    try
        return Float64(f())
    catch
        return NaN
    end
end

# `f(law)` for the offspring law with code `kind`. Each branch calls `f` on a
# concrete type, so the compiler sees every case.
function with_offspring(f, kind::Integer, p1::Float64, p2::Float64)
    kind == 0 && return f(Poisson(p1))
    kind == 1 && return f(EpiBranch.NegBin(p1, p2))
    kind == 2 && return f(EpiBranch.PoissonLognormal(p1, p2))
    kind == 3 && return f(EpiBranch.PoissonWeibull(p1, p2))
    throw(ArgumentError("unknown offspring code $kind"))
end

# `f(law)` for the delay distribution with code `kind`.
function with_delay(f, kind::Integer, p1::Float64, p2::Float64)
    kind == 0 && return f(Exponential(p1))
    kind == 1 && return f(Gamma(p1, p2))
    kind == 2 && return f(LogNormal(p1, p2))
    kind == 3 && return f(Weibull(p1, p2))
    throw(ArgumentError("unknown delay code $kind"))
end

# The chain-size law for offspring code `kind`, passed to `f`.
function with_chain_size_law(f, kind::Integer, p1::Float64, p2::Float64)
    kind == 4 && return f(EpiBranch.PoissonGammaChainSize(p1, p2))
    return with_offspring(d -> f(chain_size_distribution(d)), kind, p1, p2)
end

function fill_nan!(out::Ptr{Cdouble}, n::Integer)
    for i in 1:n
        unsafe_store!(out, NaN, i)
    end
    return nothing
end

function store!(out::Ptr{Cdouble}, values)
    for (i, v) in enumerate(values)
        unsafe_store!(out, Float64(v), i)
    end
    return nothing
end

# Runs `f()`, which returns the numbers to store in `out`, and stores NaN in
# their place if it throws.
function store_or_nan(f, out::Ptr{Cdouble}, n::Integer)
    try
        store!(out, f())
        return Cint(0)
    catch
        fill_nan!(out, n)
        return Cint(-1)
    end
end

# ── Extinction and containment ───────────────────────────────────────

Base.@ccallable function extinction_probability(R::Cdouble, k::Cdouble)::Cdouble
    return nan_on_error(() -> EpiBranch.extinction_probability(R, k))
end

Base.@ccallable function epidemic_probability(R::Cdouble, k::Cdouble)::Cdouble
    return nan_on_error(() -> EpiBranch.epidemic_probability(R, k))
end

Base.@ccallable function probability_contain(
        R::Cdouble, k::Cdouble, ind_control::Cdouble, pop_control::Cdouble
    )::Cdouble
    return nan_on_error(
        () -> EpiBranch.probability_contain(R, k; ind_control, pop_control)
    )
end

# Offspring of a wild-type case are negative binomial with dispersion `k`
# (Poisson for `k = Inf`).
Base.@ccallable function emergence_probability(
        R_wild::Cdouble, R_adapted::Cdouble, mutation_probability::Cdouble,
        k::Cdouble
    )::Cdouble
    return nan_on_error() do
        if isinf(k)
            EpiBranch.emergence_probability(R_wild, R_adapted, mutation_probability)
        else
            EpiBranch.emergence_probability(
                R_wild, R_adapted, mutation_probability;
                dist_fn = R -> EpiBranch.NegBin(R, k)
            )
        end
    end
end

# ── Superspreading ───────────────────────────────────────────────────

Base.@ccallable function proportion_transmission(
        R::Cdouble, k::Cdouble, prop_cases::Cdouble
    )::Cdouble
    return nan_on_error(() -> EpiBranch.proportion_transmission(R, k; prop_cases))
end

Base.@ccallable function proportion_cases_individual(
        R::Cdouble, k::Cdouble, prop_transmission::Cdouble
    )::Cdouble
    return nan_on_error(
        () -> EpiBranch.proportion_cases_individual(R, k; prop_transmission)
    )
end

Base.@ccallable function proportion_cases_offspring(
        R::Cdouble, k::Cdouble, prop_transmission::Cdouble
    )::Cdouble
    return nan_on_error(
        () -> EpiBranch.proportion_cases_offspring(R, k; prop_transmission)
    )
end

Base.@ccallable function proportion_cluster_size(
        R::Cdouble, k::Cdouble, cluster_size::Cint
    )::Cdouble
    return nan_on_error(
        () -> EpiBranch.proportion_cluster_size(R, k; cluster_size = Int(cluster_size))
    )
end

# Writes `R` and `R_net` to `out[1:2]`.
Base.@ccallable function heterogeneous_contact_R(
        mean_contacts::Cdouble, sd_contacts::Cdouble, duration::Cdouble,
        prob_transmission::Cdouble, out::Ptr{Cdouble}
    )::Cint
    return store_or_nan(out, 2) do
        r = EpiBranch.heterogeneous_contact_R(
            mean_contacts, sd_contacts, duration, prob_transmission
        )
        (r.R, r.R_net)
    end
end

# ── End of outbreak ──────────────────────────────────────────────────

# Negative binomial offspring with mean `R` and dispersion `k` (Poisson for
# `k = Inf`) and a generation time of delay family `kind`, `τ` after the case.
Base.@ccallable function end_of_outbreak_probability(
        R::Cdouble, k::Cdouble, kind::Cint, g1::Cdouble, g2::Cdouble, τ::Cdouble
    )::Cdouble
    return nan_on_error() do
        with_delay(kind, g1, g2) do gt
            if isinf(k)
                EpiBranch.end_of_outbreak_probability(Poisson(R), gt, τ)
            else
                EpiBranch.end_of_outbreak_probability(R, k, gt, τ)
            end
        end
    end
end

# ── Households ───────────────────────────────────────────────────────

# Writes the probabilities of final sizes `n_initial, …, size` to
# `out[1:size - n_initial + 1]`, for contact intervals of delay family `kind`
# and an infectious window of fixed length `window`.
Base.@ccallable function household_final_size(
        size::Cint, kind::Cint, k1::Cdouble, k2::Cdouble, window::Cdouble,
        n_initial::Cint, out::Ptr{Cdouble}
    )::Cint
    n_out = max(Int(size) - Int(n_initial) + 1, 0)
    return store_or_nan(out, n_out) do
        with_delay(kind, k1, k2) do kernel
            # Without the extended-precision fallback, which `juliac --trim`
            # cannot compile: a household that needs it gives NaN.
            probs(
                EpiBranch._household_final_size(
                    Val(false), Int(size), kernel, window, Int(n_initial)
                )
            )
        end
    end
end

# ── Reproduction number ──────────────────────────────────────────────

Base.@ccallable function reproduction_number(
        kind::Cint, p1::Cdouble, p2::Cdouble
    )::Cdouble
    return nan_on_error() do
        with_offspring(kind, p1, p2) do d
            EpiBranch.reproduction_number(d)
        end
    end
end

# Multi-type offspring from the next-generation matrix `M` of `n` types, stored
# column by column, whose entry `[i, j]` is the expected number of type-`i`
# cases from a type-`j` case. Each type's total count is Poisson, or negative
# binomial with dispersion `k`.
function multi_type_offspring(M::Ptr{Cdouble}, n::Integer, k::Float64)
    matrix = copy(unsafe_wrap(Array, M, (Int(n), Int(n))))
    if isinf(k)
        return EpiBranch.MultiTypeOffspring(matrix, R -> Poisson(R))
    end
    return EpiBranch.MultiTypeOffspring(matrix, R -> EpiBranch.NegBin(R, k))
end

Base.@ccallable function reproduction_number_multi_type(
        M::Ptr{Cdouble}, n::Cint, k::Cdouble
    )::Cdouble
    return nan_on_error(
        () -> EpiBranch.reproduction_number(multi_type_offspring(M, n, k))
    )
end

# Writes the extinction probability of each type of index case to `out[1:n]`.
Base.@ccallable function extinction_probability_multi_type(
        M::Ptr{Cdouble}, n::Cint, k::Cdouble, out::Ptr{Cdouble}
    )::Cint
    return store_or_nan(out, Int(n)) do
        EpiBranch.extinction_probability(multi_type_offspring(M, n, k))
    end
end

# ── Chain sizes and lengths ──────────────────────────────────────────

# Offspring code 4 is a Poisson-gamma chain-size law with gamma shape `p1` and
# mean `p2`; the other codes are offspring laws.
Base.@ccallable function chain_size_logpdf(
        kind::Cint, p1::Cdouble, p2::Cdouble, size::Cint
    )::Cdouble
    return nan_on_error() do
        with_chain_size_law(kind, p1, p2) do law
            logpdf(law, Int(size))
        end
    end
end

# Log-likelihood of `n` chain sizes read from `sizes`.
Base.@ccallable function chain_size_loglik(
        kind::Cint, p1::Cdouble, p2::Cdouble, sizes::Ptr{Cint}, n::Cint
    )::Cdouble
    return nan_on_error() do
        data = EpiBranch.ChainSizes(Int.(unsafe_wrap(Array, sizes, Int(n))))
        with_chain_size_law(kind, p1, p2) do law
            EpiBranch.loglikelihood(data, law)
        end
    end
end

# Log-likelihood of `n` chain lengths read from `lengths`, for Poisson or
# negative binomial offspring (codes 0 and 1) with `n_initial` index cases per
# chain.
function chain_length_ll(
        kind::Integer, p1::Float64, p2::Float64, data::EpiBranch.ChainLengths,
        n_initial::Int
    )
    kind == 0 && return EpiBranch.loglikelihood(data, Poisson(p1); n_initial)
    kind == 1 && return EpiBranch.loglikelihood(data, EpiBranch.NegBin(p1, p2); n_initial)
    throw(ArgumentError("unknown offspring code $kind"))
end

Base.@ccallable function chain_length_loglik(
        kind::Cint, p1::Cdouble, p2::Cdouble, lengths::Ptr{Cint}, n::Cint,
        n_initial::Cint
    )::Cdouble
    return nan_on_error() do
        data = EpiBranch.ChainLengths(Int.(unsafe_wrap(Array, lengths, Int(n))))
        chain_length_ll(kind, p1, p2, data, Int(n_initial))
    end
end
