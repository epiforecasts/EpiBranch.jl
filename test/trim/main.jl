include(joinpath(@__DIR__, "..", "..", "trim", "entry.jl"))

# Each argument is a function name followed by its numbers, in the order of the
# C function's arguments with any vector last; prints the result, one line per
# argument.
function print_numbers(values)
    println(Core.stdout, join(repr.(values), ' '))
    return nothing
end

function run_line(line::String)
    parts = split(line, ' ')
    name = parts[1]
    a = parse.(Float64, parts[2:end])
    if name == "extinction_probability"
        print_numbers((extinction_probability(a[1], a[2]),))
    elseif name == "epidemic_probability"
        print_numbers((epidemic_probability(a[1], a[2]),))
    elseif name == "probability_contain"
        print_numbers((probability_contain(a[1], a[2], a[3], a[4]),))
    elseif name == "emergence_probability"
        print_numbers((emergence_probability(a[1], a[2], a[3], a[4]),))
    elseif name == "proportion_transmission"
        print_numbers((proportion_transmission(a[1], a[2], a[3]),))
    elseif name == "proportion_cases_individual"
        print_numbers((proportion_cases_individual(a[1], a[2], a[3]),))
    elseif name == "proportion_cases_offspring"
        print_numbers((proportion_cases_offspring(a[1], a[2], a[3]),))
    elseif name == "proportion_cluster_size"
        print_numbers((proportion_cluster_size(a[1], a[2], Cint(a[3])),))
    elseif name == "heterogeneous_contact_R"
        out = zeros(2)
        status = GC.@preserve out heterogeneous_contact_R(a[1], a[2], a[3], a[4], pointer(out))
        print_numbers(status == 0 ? out : [NaN, NaN])
    elseif name == "end_of_outbreak_probability"
        print_numbers(
            (end_of_outbreak_probability(a[1], a[2], Cint(a[3]), a[4], a[5], a[6]),)
        )
    elseif name == "household_final_size"
        n_out = max(Int(a[1]) - Int(a[6]) + 1, 1)
        out = zeros(n_out)
        status = GC.@preserve out household_final_size(
            Cint(a[1]), Cint(a[2]), a[3], a[4], a[5], Cint(a[6]), pointer(out)
        )
        print_numbers(status == 0 ? out : fill(NaN, n_out))
    elseif name == "reproduction_number"
        print_numbers((reproduction_number(Cint(a[1]), a[2], a[3]),))
    elseif name == "reproduction_number_multi_type"
        n = Int(a[1])
        M = a[3:end]
        value = GC.@preserve M reproduction_number_multi_type(pointer(M), Cint(n), a[2])
        print_numbers((value,))
    elseif name == "extinction_probability_multi_type"
        n = Int(a[1])
        M = a[3:end]
        out = zeros(n)
        status = GC.@preserve M out extinction_probability_multi_type(
            pointer(M), Cint(n), a[2], pointer(out)
        )
        print_numbers(status == 0 ? out : fill(NaN, n))
    elseif name == "chain_size_logpdf"
        print_numbers((chain_size_logpdf(Cint(a[1]), a[2], a[3], Cint(a[4])),))
    elseif name == "chain_size_loglik"
        sizes = Cint.(a[4:end])
        value = GC.@preserve sizes chain_size_loglik(
            Cint(a[1]), a[2], a[3], pointer(sizes), Cint(length(sizes))
        )
        print_numbers((value,))
    elseif name == "chain_length_loglik"
        lengths = Cint.(a[5:end])
        value = GC.@preserve lengths chain_length_loglik(
            Cint(a[1]), a[2], a[3], pointer(lengths), Cint(length(lengths)), Cint(a[4])
        )
        print_numbers((value,))
    else
        print_numbers((NaN,))
    end
    return nothing
end

function (@main)(args::Vector{String})::Cint
    for line in args
        run_line(String(line))
    end
    return 0
end
