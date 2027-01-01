# ── Susceptible-level mixtures ───────────────────────────────────────
#
# A susceptible a `susceptibility` effect modifies contributes the log-sum-exp
# over its mixture components of the log weight plus the escape and event terms
# under that component's modifier. One it leaves alone contributes through the same
# `_component_loglik` with no modifier.

# The mixture of each susceptible the effect modifies, by host id, or `nothing`
# when it modifies none, which evaluates the layer exactly as without an effect.
_host_mixtures(::Nothing, data, layout) = nothing
function _host_mixtures(effect, data, hosts)
    mixtures = Dict{Int, Any}()
    for j in hosts
        mixture = susceptibility_components(effect, _layer_host(data, j))
        mixture === nothing || (mixtures[j] = mixture)
    end
    return isempty(mixtures) ? nothing : mixtures
end

# The number type of the mixtures' weights and modifiers, so that an effect's
# fitted parameters (AD values) survive the reduction.
_mixtures_partype(::Nothing) = Union{}
function _mixtures_partype(mixtures::AbstractDict)
    return foldl(values(mixtures); init = Union{}) do S, mixture
        foldl(mixture; init = S) do S2, (weight, modifier)
            promote_type(S2, typeof(weight), _modifier_partype(modifier))
        end
    end
end
_modifier_partype(::Nothing) = Union{}
function _modifier_partype(m::HazardScaling)
    return promote_type(
        typeof(m.start), typeof(_scaling_at(m.factor, zero(m.start))), typeof(m.duration)
    )
end
function _modifier_partype(m::FiniteMixture)
    return foldl(m.components; init = Union{}) do S, (weight, modifier)
        promote_type(S, typeof(weight), _modifier_partype(modifier))
    end
end
function _modifier_partype(m::IntegratedScaling)
    return promote_type(
        Distributions.partype(m.law), _modifier_partype(m.build(max(minimum(m.law), 0)))
    )
end

# The infectiousness scaling of each infector in `hosts`' rows, by host id, or
# `nothing` when the effect scales none, which evaluates the layer exactly as
# without one.
_infector_scalings(::Nothing, data, layout, positions) = nothing
function _infector_scalings(effect, data, layout, positions)
    scalings = Dict{Int, Any}()
    for g in positions
        for k in layout.sus_row_ranges[g]
            r = layout.sus_row_order[k]
            layout.is_ext[r] && continue
            i = layout.infector[r]
            haskey(scalings, i) && continue
            scaling = infectiousness_scaling(effect, _layer_host(data, i))
            scaling === nothing || (scalings[i] = scaling)
        end
    end
    return isempty(scalings) ? nothing : scalings
end

_scalings_partype(::Nothing) = Union{}
function _scalings_partype(scalings::AbstractDict)
    return foldl(values(scalings); init = Union{}) do S, scaling
        promote_type(S, _modifier_partype(scaling))
    end
end

# A pair kernel with the infector's infectiousness scaling applied: the hazard
# at time `s` after the row opens, at calendar time `origin + s`, is the
# kernel's times the scaling's factor there. It lets the susceptible's own
# modifier act on top, since both only read the kernel's hazard and cumulative
# hazard.
struct _InfectorScaled{K, S <: HazardScaling, T <: Real} <: ContinuousUnivariateDistribution
    kernel::K
    scaling::S
    origin::T
end

_infector_kernel(pk, ::Nothing, i, origin) = pk
function _infector_kernel(pk, scalings, i, origin)
    scaling = get(scalings, i, nothing)
    return scaling === nothing ? pk : _InfectorScaled(pk, scaling, origin)
end

function SurvivalDistributions.cumhazard(k::_InfectorScaled, s::Real)
    return _scaled_cumhazard(k.scaling, k.kernel, k.origin, s)
end
function SurvivalDistributions.loghazard(k::_InfectorScaled, s::Real)
    return _scaled_loghazard(k.scaling, _loghazard(k.kernel, s), k.origin + s)
end
function SurvivalDistributions.hazard(k::_InfectorScaled, s::Real)
    m = k.scaling
    t = k.origin + s
    (t < m.start || t - m.start >= m.duration) && return hazard(k.kernel, s)
    return hazard(k.kernel, s) * _scaling_at(m.factor, t - m.start)
end
Base.minimum(k::_InfectorScaled) = minimum(k.kernel)
Base.maximum(k::_InfectorScaled) = maximum(k.kernel)
function Distributions.partype(k::_InfectorScaled)
    return promote_type(Distributions.partype(k.kernel), _modifier_partype(k.scaling))
end

# Cumulative hazard of `kernel` over row-relative time `[0, stop]` (calendar time
# `origin` plus that), under a modifier. A constant factor splits the integral
# exactly at `start`, since `cumhazard` is itself an integral of the hazard; a
# factor that varies is integrated numerically against the kernel's hazard.
_scaled_cumhazard(::Nothing, kernel, origin, stop) = _cumhazard(kernel, stop)
function _scaled_cumhazard(m::HazardScaling{<:Real, <:Real}, kernel, origin, stop)
    boundary = clamp(m.start - origin, zero(stop), stop)
    ending = _scaling_end(m, origin, boundary, stop)
    before = _cumhazard(kernel, boundary)
    tail = _cumhazard(kernel, ending) - before
    after = ending == stop ? zero(tail) : _cumhazard(kernel, stop) - _cumhazard(kernel, ending)
    # An infinite tail under a zero factor contributes nothing, where the
    # product would give NaN. A finite tail stays in the product so that the
    # derivative with respect to the factor survives a factor of exactly zero.
    iszero(m.factor) && !isfinite(tail) && return before + after
    return before + m.factor * tail + after
end
function _scaled_cumhazard(m::HazardScaling, kernel, origin, stop)
    boundary = clamp(m.start - origin, zero(stop), stop)
    ending = _scaling_end(m, origin, boundary, stop)
    before = _cumhazard(kernel, boundary)
    # A bounded profile's survival reaches zero at the top of its support, past
    # which its hazard is undefined, so the cumulative hazard is infinite there,
    # as the kernel's own `cumhazard` has it.
    # A window that closes before the effect starts has nothing to integrate,
    # and evaluating the factor there would read it before its start.
    boundary < stop || return before
    stop < maximum(kernel) || isfinite(_cumhazard(kernel, stop)) ||
        return oftype(float(before), Inf)
    during = if boundary < ending
        first(
            quadgk(
                s -> hazard(kernel, s) * _scaling_at(m.factor, origin + s - m.start),
                boundary, ending
            )
        )
    else
        zero(before)
    end
    after = ending == stop ? zero(before) : _cumhazard(kernel, stop) - _cumhazard(kernel, ending)
    return before + during + after
end

# Where, in time relative to the row's origin, the scaling ends: the end of its
# duration, or `stop` if that comes after the window or never.
function _scaling_end(m::HazardScaling, origin, boundary, stop)
    isinf(m.duration) && return stop
    return clamp(m.start + m.duration - origin, boundary, stop)
end

# The log-hazard `lh` at calendar time `t` under a modifier.
_scaled_loghazard(::Nothing, lh, t) = lh
function _scaled_loghazard(m::HazardScaling, lh, t)
    (t < m.start || t - m.start >= m.duration) && return lh
    return lh + log(_scaling_at(m.factor, t - m.start))
end

# Log-likelihood of susceptible `tj`'s rows (the range `rg` of
# `layout.sus_row_order`) with every hazard it faces under `modifier`: the
# escape over each row's at-risk window, and the log of the summed hazard at its
# infection if that falls within follow-up. With `modifier = nothing` this is
# the unmodified likelihood of the susceptible.
function _component_loglik(
        modifier, kernel, extsrc, data, layout, rg, tj, tfollow, ::Type{T},
        gaps = nothing, scalings = nothing
    ) where {T}
    infector = layout.infector
    is_ext = layout.is_ext
    tend = (isnan(tj) || tj > tfollow) ? tfollow : convert(typeof(tfollow), tj)
    ll = zero(T)
    @inbounds for k in rg
        r = layout.sus_row_order[k]
        if is_ext[r]
            extdist = community_introduction_law(extsrc, layout.sus[r])
            extdist === nothing && continue
            stop = min(tend, data.community_end)
            stop > 0 || continue
            ll -= _scaled_cumhazard(modifier, extdist, zero(stop), stop)
        else
            i = infector[r]
            ρ = layout.route[r]
            oi = _open_time(data, ρ, i)
            isfinite(oi) || continue
            oi < tend || continue
            stop = min(_close_time(data, ρ, i), tend) - oi
            stop > 0 || continue
            pk = _infector_kernel(_pair_kernel(kernel, layout, r, data), scalings, i, oi)
            rgaps = _route_gaps(kernel, ρ, gaps)
            ll -= _gapped_cumhazard(
                t -> _scaled_cumhazard(modifier, pk, oi, t),
                _host_stretches(rgaps, i), oi, stop, _host_leaky_stretches(rgaps, i)
            )
        end
    end
    (isnan(tj) || tj > tfollow) && return ll
    # The escape term can carry wider (AD) numbers than the probed `T`, as a
    # per-edge kernel's parameters are only seen on its rows.
    acc = _LogSumExpAcc{promote_type(T, typeof(ll))}()
    @inbounds for k in rg
        r = layout.sus_row_order[k]
        if is_ext[r]
            (tj >= 0 && tj <= data.community_end) || continue
            extdist = community_introduction_law(extsrc, layout.sus[r])
            extdist === nothing && continue
            _push!(acc, _scaled_loghazard(modifier, _fast_loghazard(extdist, tj), tj))
        else
            i = infector[r]
            ρ = layout.route[r]
            oi = _open_time(data, ρ, i)
            isfinite(oi) || continue
            rgaps = _route_gaps(kernel, ρ, gaps)
            if oi <= tj && tj < _close_time(data, ρ, i) && !_removed_at(rgaps, i, tj)
                pk = _infector_kernel(_pair_kernel(kernel, layout, r, data), scalings, i, oi)
                lh = _loghazard(pk, tj - oi) + _leak_log_at(rgaps, i, tj)
                _push!(acc, _scaled_loghazard(modifier, lh, tj))
            end
        end
    end
    v = _value(acc)
    _is_minus_inf(v) === true && return T(-Inf)
    return ll + v
end

# The log of a weighted sum of exponentials, `log(sum(w * exp(l)))` over
# `(w, l)` pairs, shifted by the largest finite `l`. Components at `-Inf` drop
# out, and the result is `-Inf` when none remain.
function _weighted_logsumexp(terms, ::Type{T}) where {T}
    m = T(-Inf)
    for (_, l) in terms
        _is_minus_inf(l) && continue
        m = _is_minus_inf(m) ? T(l) : max(m, T(l))
    end
    _is_minus_inf(m) && return T(-Inf)
    total = zero(T)
    for (weight, l) in terms
        _is_minus_inf(l) || (total += weight * exp(l - m))
    end
    return m + log(total)
end

# One modified susceptible's contribution: the log of its mixture.
function _mixture_loglik(
        mixture, kernel, extsrc, data, layout, g, tfollow, ::Type{T}, gaps = nothing,
        scalings = nothing
    ) where {T}
    j = layout.sus_unique[g]
    rg = layout.sus_row_ranges[g]
    tj = data.infection_time[j]
    # The weights enter linearly, never through `log(weight)`: a weight of
    # exactly zero would otherwise drop its component, and with it the
    # derivative of the mixture with respect to that weight.
    tend = (isnan(tj) || tj > tfollow) ? tfollow : tj
    terms = map(mixture) do (weight, modifier)
        weight => _loglik_under(modifier, tend, T) do m
            _component_loglik(m, kernel, extsrc, data, layout, rg, tj, tfollow, T, gaps, scalings)
        end
    end
    return _weighted_logsumexp(terms, T)
end

# The log-likelihood of a person under a modifier, `loglik(m)` evaluating one
# plain modifier. A mixture is evaluated over its components or integrated over
# its law. A duration's integral stops at the end of the person's follow-up,
# `tend`, since a protection that outlasts it changes nothing: the rest of the
# law's mass sits on the value at `tend`, through its survival function.
_loglik_under(loglik, m::Union{Nothing, HazardScaling}, tend, ::Type{T}) where {T} = loglik(m)
function _loglik_under(loglik, m::FiniteMixture, tend, ::Type{T}) where {T}
    terms = map(m.components) do (weight, modifier)
        weight => _loglik_under(loglik, modifier, tend, T)
    end
    return _weighted_logsumexp(terms, T)
end
function _loglik_under(loglik, m::IntegratedScaling, tend, ::Type{T}) where {T}
    density(x) = pdf(m.law, x) * exp(_loglik_under(loglik, m.build(x), tend, T))
    lo = max(minimum(m.law), 0)
    if m.start === nothing
        value, _ = quadgk(density, lo, maximum(m.law))
        return log(value)
    end
    horizon = tend - m.start
    horizon <= lo && return _loglik_under(loglik, m.build(max(horizon, zero(horizon)) + 1), tend, T)
    value, _ = quadgk(density, lo, horizon)
    # A protection outlasting the follow-up still holds at an infection on its
    # last day, so the tail is built with a duration one day beyond it.
    tail = ccdf(m.law, horizon) * exp(_loglik_under(loglik, m.build(horizon + 1), tend, T))
    return log(value + tail)
end


function pairwise_surv_loglik(
        kernel, data::InfectionLayer; external_hazard = 0.0,
        susceptibility = nothing
    )
    layout = compile_contact_pairs(data; external_hazard)
    return pairwise_surv_loglik(kernel, data, layout; external_hazard, susceptibility)
end
