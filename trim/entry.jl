# C-callable entry points to the closed-form functions that compile under
# `juliac --trim=safe`. Each returns NaN where the Julia function would throw,
# because an exception that crosses the C boundary ends the host process.
using EpiBranch
using Distributions

function nan_on_error(f)
    try
        return Float64(f())
    catch
        return NaN
    end
end

Base.@ccallable function extinction_probability(R::Cdouble, k::Cdouble)::Cdouble
    return nan_on_error(() -> EpiBranch.extinction_probability(R, k))
end

Base.@ccallable function probability_contain(
        R::Cdouble, k::Cdouble, ind_control::Cdouble, pop_control::Cdouble
    )::Cdouble
    return nan_on_error(
        () -> EpiBranch.probability_contain(R, k; ind_control, pop_control)
    )
end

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

Base.@ccallable function chain_size_logpdf(R::Cdouble, k::Cdouble, size::Cint)::Cdouble
    return nan_on_error(
        () -> logpdf(chain_size_distribution(NegBin(R, k)), Int(size))
    )
end
