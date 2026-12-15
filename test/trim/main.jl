include(joinpath(@__DIR__, "..", "..", "trim", "entry.jl"))

# Prints the results for the arguments in `ARGS`, so the test can compare them
# with the same calls in an ordinary Julia session. A line is the function name
# followed by its numeric arguments.
function (@main)(args::Vector{String})::Cint
    for line in args
        parts = split(line, ' ')
        a = parse.(Float64, parts[2:end])
        name = parts[1]
        value = if name == "extinction_probability"
            extinction_probability(a[1], a[2])
        elseif name == "probability_contain"
            probability_contain(a[1], a[2], a[3], a[4])
        elseif name == "proportion_transmission"
            proportion_transmission(a[1], a[2], a[3])
        elseif name == "proportion_cases_individual"
            proportion_cases_individual(a[1], a[2], a[3])
        else
            chain_size_logpdf(a[1], a[2], Cint(a[3]))
        end
        println(Core.stdout, repr(value))
    end
    return 0
end
