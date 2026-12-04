module EpiBranchGraphsExt

using EpiBranch: EpiBranch, NetworkProcess
using Graphs: AbstractGraph, vertices, neighbors

"""
    NetworkProcess(g::Graphs.AbstractGraph, kernel; kwargs...)

Build a `NetworkProcess` over a Graphs.jl graph, one node per vertex with each
vertex's `neighbors` as its contacts. For a directed graph these are the
out-neighbours. `kernel` is as in the adjacency-list constructor.
"""
function EpiBranch.NetworkProcess(g::AbstractGraph, kernel; kwargs...)
    adjacency = [collect(neighbors(g, v)) for v in vertices(g)]
    return NetworkProcess(adjacency, kernel; kwargs...)
end

end # module
