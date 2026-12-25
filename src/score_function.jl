function _loglik_gradient(f, θ)
    throw(
        ArgumentError(
            "score_function_gradient differentiates the likelihood with ForwardDiff.jl; " *
                "load it with `using ForwardDiff`."
        )
    )
end

# Compares two values field by field. `==` and `isequal` on a struct without its
# own method compare array fields by identity. Two builds holding equal arrays
# (the weights of a mixture, say) would then look different. Types with their own
# equality, such as `Set`, strings and types, are leaves.
_same_fields(a, b) = isequal(a, b)
function _same_fields(a::T, b::T) where {T}
    (
        isbitstype(T) || a isa Union{AbstractArray, AbstractSet, AbstractString, Type, Function} ||
            !isstructtype(T) || fieldcount(T) == 0
    ) && return isequal(a, b)
    return all(
        isdefined(a, k) == isdefined(b, k) &&
            (!isdefined(a, k) || _same_fields(getfield(a, k), getfield(b, k)))
            for k in 1:fieldcount(T)
    )
end
function _same_fields(a::AbstractDict, b::AbstractDict)
    return length(a) == length(b) &&
        all(haskey(b, k) && _same_fields(v, b[k]) for (k, v) in a)
end
function _same_fields(a::AbstractArray, b::AbstractArray)
    return size(a) == size(b) && all(_same_fields(x, y) for (x, y) in zip(a, b))
end

# Vaccinations are left out. The likelihood reads them through their
# susceptibility components, so a parameter in one has a score.
_unseen_interventions(model) = filter(!Base.Fix2(isa, AbstractVaccination), model.interventions)

"""
    score_function_gradient(build, θ, outcome; n_runs = 1000, seed = 1, kwargs...)

Estimate the gradient with respect to `θ` of the expected value of `outcome`
over simulations of a model with an infection record and a likelihood, by the score-function
estimator: the mean of `outcome(state)` times the gradient of the
log-likelihood of the simulated infection record.

`build(θ)` returns a `ModelSpec` for which [`infections`](@ref) reads the record and
`loglikelihood` evaluates it, and
for which [`infection_likelihood_compatible`](@ref) holds. `outcome(state)`
returns a real number. `kwargs` go to `simulate`, except that `max_time`,
`max_cases`, `max_generations` and `stopping_rules` are refused: they censor the
record, which the likelihood does not model. Throws an `ArgumentError` if a
parameter enters an intervention other than a vaccination (for example its
delay), the progression or the attributes, or if the score of a parameter is
zero in every run. Needs `ForwardDiff` loaded.

Run `i` uses `Xoshiro(seed + i)`, so the same `seed` gives common random
numbers at every `θ`. Each component has its own control variate.

A progression that reaches `:susceptible_again` is refused with an `ArgumentError`,
because the record holds only the latest infection of each person.

Returns a named tuple with `gradient`, its standard error `stderr`, the mean
`outcome` as `value`, and the per-run `outcomes` and `scores` (a runs by
parameters matrix).
"""
function score_function_gradient(
        build, θ::AbstractVector{<:Real}, outcome;
        n_runs::Integer = 1000, seed::Integer = 1, kwargs...
    )
    n_runs >= 2 || throw(ArgumentError("n_runs must be at least 2"))
    for key in (:max_time, :max_cases, :max_generations, :stopping_rules)
        get(kwargs, key, nothing) === nothing || throw(
            ArgumentError(
                "score_function_gradient does not support `$key`: the likelihood treats " *
                    "the censored record as complete, which biases the estimate"
            )
        )
    end
    θ = float.(θ)
    model = build(θ)
    model isa ModelSpec || throw(ArgumentError("build(θ) must return a ModelSpec"))
    for j in eachindex(θ)
        step = 1.0e-3 * max(abs(θ[j]), 1.0)
        θj = copy(θ)
        θj[j] += step
        # Step the other way if `θ[j]` sits at the upper edge of its domain.
        perturbed = try
            build(θj)
        catch err
            err isa Union{DomainError, ArgumentError} || rethrow()
            θj[j] = θ[j] - step
            build(θj)
        end
        _same_fields(_unseen_interventions(perturbed), _unseen_interventions(model)) || throw(
            ArgumentError(
                "parameter $j enters an intervention, whose density the likelihood " *
                    "of the infection record does not include"
            )
        )
        (
            _same_fields(perturbed.progression, model.progression) &&
                _same_fields(perturbed.attributes, model.attributes)
        ) || throw(
            ArgumentError(
                "parameter $j enters the progression or the attributes, whose density " *
                    "the likelihood of the infection record does not include"
            )
        )
    end
    outcomes = Vector{Float64}(undef, n_runs)
    scores = Matrix{Float64}(undef, n_runs, length(θ))
    for i in 1:n_runs
        state = simulate(model; rng = Random.Xoshiro(seed + i), kwargs...)
        _allows_reinfection(state) && throw(
            ArgumentError(
                "score_function_gradient does not support reinfection: the infection " *
                    "record holds only the latest infection of each person"
            )
        )
        data = infections(state, model)
        outcomes[i] = outcome(state)
        scores[i, :] = _loglik_gradient(t -> loglikelihood(data, build(t)), θ)
    end
    for j in eachindex(θ)
        all(iszero, @view scores[:, j]) && throw(
            ArgumentError(
                "the score of parameter $j is zero in every run, so the likelihood of the " *
                    "simulated infection records does not depend on it; " *
                    "it may enter only through an intervention, or `n_runs` may be too small"
            )
        )
    end
    gradient = similar(θ)
    stderr = similar(θ)
    for j in eachindex(θ)
        s = @view scores[:, j]
        denominator = sum(abs2, s)
        baseline = denominator > 0 ? sum(outcomes .* abs2.(s)) / denominator : 0.0
        terms = (outcomes .- baseline) .* s
        gradient[j] = sum(terms) / n_runs
        stderr[j] = sqrt(sum(abs2, terms .- gradient[j]) / (n_runs - 1) / n_runs)
    end
    return (; gradient, stderr, value = sum(outcomes) / n_runs, outcomes, scores)
end
