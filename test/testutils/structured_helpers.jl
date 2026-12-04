# Helpers that more than one network or household test file uses.

import ForwardDiff

# The natural history of a network or household, composed onto the process with
# a ModelSpec: a recovery removal (SIR) unless a latent step is prepended (SEIR).
_sir(ip) = [Transition(:recovered; from = :infection, delay = ip, terminal = true)]

# A ring graph on `n` nodes: each node linked to its `k` nearest neighbours on
# either side.
function ring_adjacency(n, k = 1)
    return [vcat([mod1(i - d, n) for d in 1:k], [mod1(i + d, n) for d in 1:k]) for i in 1:n]
end

# A route that proposes its own contacts instead of listing them: every one of
# `n` nodes at a constant rate, as mass action would, but with no groups and
# no bound sampling, just a direct draw per candidate.
struct _EveryoneElse
    rate::Float64
    n::Int
end
EpiBranch.proposes_own_contacts(::_EveryoneElse) = true
function EpiBranch.propose_along(
        r::_EveryoneElse, infector_id, state, open_t, close_t, capped, traits
    )
    T = typeof(open_t)
    contacts = Tuple{Int, T}[]
    window = close_t - open_t
    window > 0 || return contacts
    for id in 1:r.n
        id == infector_id && continue
        t = open_t + rand(state.rng, Exponential(inv(r.rate)))
        t <= close_t && push!(contacts, (id, t))
    end
    return contacts
end
EpiBranch.route_pair_kernel(r::_EveryoneElse, infector_id, target_id, state) =
    infector_id == target_id ? nothing : Exponential(inv(r.rate))

# Removal-stretch keys for isolation and quarantine.
const _ISOLATION_KEY = only(
    EpiBranch.removal_gap_host_times(Isolation(delay = Dirac(1.0), duration = Dirac(7.0)))
)
const _QUARANTINE_KEY = only(
    EpiBranch.removal_gap_host_times(
        ContactTracing(OnIsolation(), 1.0, Exponential(0.5), Quarantine(duration = Dirac(7.0)))
    )
)

# Newton's method on a scalar log-likelihood, returning the maximiser and its
# standard error from the observed information.
function _newton_mle(f, x0; steps = 20)
    x = x0
    d2(z) = ForwardDiff.derivative(y -> ForwardDiff.derivative(f, y), z)
    for _ in 1:steps
        x -= ForwardDiff.derivative(f, x) / d2(x)
    end
    return x, 1 / sqrt(-d2(x))
end

# Newton's method on a log-likelihood of a parameter vector, returning the
# maximiser and each parameter's standard error from the observed information.
function _newton_mle_joint(f, x0; steps = 20)
    x = copy(x0)
    for _ in 1:steps
        x -= ForwardDiff.hessian(f, x) \ ForwardDiff.gradient(f, x)
    end
    Σ = inv(-ForwardDiff.hessian(f, x))
    return x, sqrt.([Σ[i, i] for i in eachindex(x)])
end
