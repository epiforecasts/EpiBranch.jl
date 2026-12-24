# ── RingVaccination ──────────────────────────────────────────────────

"""
    RingVaccination(; leaky_efficacy, infectiousness_efficacy = 0.0,
                    all_or_nothing_efficacy = 1, coverage = 1.0,
                    delay_to_immunity = 0.0, post_exposure_efficacy = 0.0,
                    disease_efficacy = (;), eligibility_window = Inf,
                    dose_delay = 0.0, requires_dose = nothing,
                    leaky_waning = nothing, all_or_nothing_duration = Inf,
                    dose_label = :default, effect = nothing)

Vaccinate the contacts found by [`ContactTracing`](@ref) (ring vaccination),
including post-exposure prophylaxis (PEP, as in
[pepbp](https://github.com/sophiemeakin/pepbp)). Needs `ContactTracing`
among the interventions.

# Examples
```julia
# Ring vaccination of contacts and contacts of contacts
[ContactTracing(OnSymptomOnset(), 0.8, Exponential(1.0), Quarantine(duration = 7.0); depth = 2),
 RingVaccination(leaky_efficacy = 0.9, delay_to_immunity = 10.0, coverage = 0.8)]

# Post-exposure prophylaxis: a dose that takes effect before onset
# stops the infection with probability 0.6
RingVaccination(leaky_efficacy = 0.0, post_exposure_efficacy = 0.6)
```

# Arguments
- `leaky_efficacy`, `infectiousness_efficacy`, `all_or_nothing_efficacy`: the
  reduction in the probability that each later exposure of the vaccinated contact
  infects them, the probability that each onward transmission by the vaccinated
  contact is blocked once immune (default 0), and the share of contacts the
  vaccine protects at all (see [`AbstractVaccination`](@ref) for leaky and
  all-or-nothing vaccines).
- `coverage`: probability that a traced contact is actually vaccinated
  (consent, absence, exclusion criteria, logistics). Default 1. A number, a
  distribution or a function `(rng, contact) -> ...`, for example age
  dependent, or reading [`vaccine_acceptance`](@ref) to cluster refusal by
  group.
- `delay_to_immunity`: days from vaccination to immunity. Default 0, as for
  PEP; set it for a vaccine that takes time to protect.
- `post_exposure_efficacy`: probability that the dose stops an infection the
  contact already has (default 0). Needs `incubation_period` from
  [`clinical_presentation`](@ref).
- `disease_efficacy`: the reduction, given infection, in the probability that the
  vaccinated contact reaches each named state of the progression, such as
  `(symptomatic = 0.5, died = 0.9)` (default none). See "Disease" in
  [`AbstractVaccination`](@ref).
- `eligibility_window`: days after exposure beyond which a contact is no longer
  vaccinated (default `Inf`), as in filovirus protocols where vaccination
  more than about 21 days after exposure is pointless. A number or a function
  `(rng, contact) -> ...`.
- `dose_delay`, `requires_dose`: for second and later doses (below).
- `leaky_waning`, `all_or_nothing_duration`, `dose_label`: see
  [`AbstractVaccination`](@ref).
- `effect`: an [`AbstractVaccineEffect`](@ref) of your own, in place of the effect
  keywords above.

`delay_to_immunity`, `infectiousness_efficacy`, `post_exposure_efficacy` and each entry of
`disease_efficacy` take the same forms as `leaky_efficacy` (a number, a
distribution or a function `(rng, ind) -> ...`), drawn once per contact when
the dose is given. `dose_delay` is drawn when the dose is scheduled. A dose
that moves to an earlier trace draws `dose_delay` and `delay_to_immunity` again.

The window is checked on the day of vaccination, so a contact vaccinated just
inside it with a long `delay_to_immunity` is still vaccinated, and whether
immunity comes in time is then decided at each exposure. On a network or
household model, a contact not yet infected when the dose is due is
vaccinated as though the window were open, because their own exposure is not
yet known; once the race settles their infection, the dose is withdrawn if
the window turns out not to cover it, counting against no capacity from then
on.

!!! warning "The window is measured to *this* dose, `dose_delay` included"
    A second dose is given `dose_delay` days after the trace, and the window
    is checked against that day. Copying a first dose's
    `eligibility_window` onto a booster therefore rejects almost every
    booster, because `dose_delay` alone usually exceeds the window. Leave a
    later dose at the default `Inf` unless the protocol has a deadline on
    that dose itself.

# Post-exposure and infectiousness effects

`post_exposure_efficacy` can stop an infection when immunity (vaccination
plus `delay_to_immunity`) arrives after the exposure but before the contact's
symptom onset. A stopped infection transmits as usual until immunity arrives
and not at all afterwards. It never has symptoms, so nothing triggered by
onset happens (isolation, tracing, onset-timed transitions), and no
transition in the `progression` takes effect at or after that time, so there
is no later hospitalisation, death or other outcome; transitions before it
stand. A stopped infection is still a case: it is counted by
[`chain_statistics`](@ref) and listed by [`linelist`](@ref) with no onset date
and a `date_infection_aborted` column. Where immunity is already in place at
the exposure, the dose instead prevents the infection with the same
probability. That is all it does for a contact who never has symptoms, so such
a contact exposed before immunity is not protected. `post_exposure_efficacy`
therefore already covers every exposure `leaky_efficacy` would; set one or the
other, because setting both counts the protection twice.

`infectiousness_efficacy` leaves the contact's infection and illness in place but
prevents each of their transmissions after immunity with this probability,
whenever their onset is. It therefore also reduces onward cases from contacts
already infected when vaccinated. `post_exposure_efficacy` and
`infectiousness_efficacy` act independently, giving a vaccine that stops some
infections and reduces the infectiousness of the rest. Setting `leaky_efficacy` and
`infectiousness_efficacy` to the same value gives a vaccine that acts equally on
susceptibility and infectiousness.

!!! warning "`leaky_efficacy` changes nothing when contacts are traced after their infector is isolated"
    By default `ContactTracing` reaches a contact once its infector has
    been isolated, and perfect `Isolation` already prevents every later
    transmission to that contact. A dose acting only through `leaky_efficacy`
    then leaves results unchanged, with or without quarantine
    (`action = FlagOnly()`). `leaky_efficacy` has infections to prevent
    only when a contact can still be infected after being traced: with
    leaky isolation (`post_isolation_transmission > 0`), when tracing
    starts before isolation (for example `eligibility = OnSymptomOnset()`),
    or in a `depth > 1` ring through people who keep transmitting after
    being traced. `infectiousness_efficacy` acts on the contact's own later
    transmission, which quarantine already prevents, so it matters when
    tracing does not quarantine; `post_exposure_efficacy` acts on the
    infection the contact already has. Under quarantine,
    `post_exposure_efficacy` can lower containment, because a stopped
    infection never has symptoms and so no longer triggers tracing of the
    people it infected before the dose.

# Disease

`disease_efficacy` does not change transmission. It lowers the probability that
a transition of the `progression` into a named state happens, for a case that is
immune when the transition starts, for example a lower case fatality ratio among
vaccinated cases:

```julia
RingVaccination(leaky_efficacy = 0.6, disease_efficacy = (admitted = 0.5, died = 0.7))
```

The case's `Hospitalisation` and `Death` read nothing of the vaccine: their
`probability` is multiplied by `1 - 0.5` and `1 - 0.7`. See "Disease" in
[`AbstractVaccination`](@ref).

`leaky_waning` does not apply to `disease_efficacy`, so with `leaky_waning` set,
protection against infection fades while protection against disease stays. To
make it fade too, give the transition a `probability` that applies the decay
itself, from immunity to the transition's start, and leave the state out of
`disease_efficacy`.

# Second and later doses

A dose is given at the trace, or `dose_delay` days after it.
`requires_dose` names a dose the contact must have received by the time this
dose is due; a contact without it does not get this dose. It can also be a
rule of your own, read by [`has_required_dose`](@ref EpiBranch.has_required_dose). A prime-boost
schedule is two `RingVaccination`s:

```julia
[
    RingVaccination(leaky_efficacy = 0.6, delay_to_immunity = 21.0,
        coverage = 0.8, dose_label = :prime),
    RingVaccination(leaky_efficacy = 0.5, dose_delay = Uniform(28.0, 42.0),
        delay_to_immunity = 14.0, coverage = 0.9,
        requires_dose = :prime, dose_label = :boost),
]
```

The boost is given on average five weeks after the trace to 90% of those
primed (the other 10% lost to follow-up) and protects 14 days later. Doses
act independently, so reaching 80% protection in total from a 60% prime
needs `leaky_efficacy = 0.5` on the boost (`(0.8 - 0.6) / (1 - 0.6)`), the
protection it adds among those the prime left unprotected.

List a dose after the dose it requires: interventions are applied in order,
so a boost listed first would find no prime and never be given. The required
dose may come from any vaccination, such as a [`MassVaccination`](@ref)
prime; a contact whose prime falls after the boost is due is not boosted.
Between two ring doses, a boost `dose_delay` shorter than the prime's is
rejected when the [`ModelSpec`](@ref) is built, because the boost could never
be given. A `dose_delay` drawn from a distribution is rejected when even its
longest delay falls before the prime's shortest, and gives a warning when the
two ranges overlap, because contacts whose draws come out in the wrong order
go without the boost. A function, or a distribution without a known range,
cannot be checked in advance; a dose whose draw falls before the required dose
is then skipped for that contact.

A dose is recorded when it is due, whether or not the contact was infected
in the meantime, so counts of later doses are counts of doses scheduled.

In network and household models, infectors settle in order of infection, not
of isolation, so a contact can be traced late from one infector and later
traced earlier still from a second infector whose own isolation came first. A
contact has their dose moved to the earliest trace found rather than
staying at the first, and a contact settled before any dose gets one from a
later trace. A dose given to a settled contact leaves their
infection, onset and onward transmission unchanged. A dose another vaccination already
gave keeps its date.

A person traced only after their own infection has settled is given a dose, but
the dose does not change their infection, onset or onward transmission.
`post_exposure_efficacy` and `infectiousness_efficacy` therefore understate the
effect of the dose for them. On a random network of 300 nodes with a mean of six
contacts, `ContactTracing` (`depth = 2`) from symptom onset and both efficacies
0.8, such people were 2% of cases with 90% of contacts traced and 11% with 50%
traced (measured before these contacts were given a dose). At
most 3% of cases were infected by these people after a dose could have taken
effect. The final size is therefore overstated by at most that share times
`infectiousness_efficacy`.

`leaky_waning` scales `leaky_efficacy`, `infectiousness_efficacy` and `post_exposure_efficacy` by
the time since this contact became immune. Post-exposure protection acts the
moment immunity arrives and uses `leaky_waning(0)`, so a `leaky_waning` that builds up
first, such as `dt -> min(1, dt / 14)`, stops no infections.

For extension authors: each contact's dose is recorded in `ind.state` under
`:vaccinated`, `:vaccination_time`, `:vaccine_draw`, `:immunity_time` and
`:disease_efficacy` (with the `dose_label` as a suffix for a non-default
label), plus `:post_exposure_efficacy` when it varies between people.
"""
struct RingVaccination{V <: AbstractVaccineEffect, C, DD, R, W, PE} <: AbstractVaccination
    effect::V
    coverage::C
    dose_delay::DD
    requires_dose::R
    eligibility_window::W
    post_exposure_efficacy::PE
end

function RingVaccination(;
        coverage = 1.0, dose_delay = 0.0, requires_dose = nothing,
        eligibility_window = Inf, post_exposure_efficacy = 0.0,
        effect = nothing, keywords...
    )
    _check_effect_keywords(
        RingVaccination,
        (
            :coverage, :dose_delay, :requires_dose, :eligibility_window,
            :post_exposure_efficacy,
        ), keywords
    )
    _check_probability(coverage, "coverage")
    _check_not_nan(dose_delay, "dose_delay")
    return RingVaccination(
        _effect_from(RingVaccination, effect, keywords), coverage, dose_delay,
        requires_dose, eligibility_window, post_exposure_efficacy
    )
end

vaccine_effect(rv::RingVaccination) = getfield(rv, :effect)

function required_fields(rv::RingVaccination)
    return _maybe_positive(rv.post_exposure_efficacy) ? [:traced, :incubation_period] : [:traced]
end
required_dose(rv::RingVaccination) = rv.requires_dose

# Full-strength post-exposure efficacy of dose `rv` for `ind`: the scalar off
# the intervention, or the draw stored when the dose was given. A contact with
# no dose of this vaccination has no draw stored and reads zero, and so does a
# person the dose does not protect.
function _post_exposure_efficacy(rv::RingVaccination, ind)
    return dose_value(
        rv.post_exposure_efficacy, _post_exposure_efficacy_key,
        dose_label(rv), ind
    )
end

function record_effect_draws!(rv::RingVaccination, contact, label, rng)
    store_draw!(
        rv.post_exposure_efficacy, _post_exposure_efficacy_key, label, contact,
        rng
    )
    return nothing
end

# Contact-side risk. `leaky_efficacy` blocks an exposure that comes after immunity,
# and so does `post_exposure_efficacy`: a dose whose immunity is already in
# place when the contact is exposed prevents the infection outright, the limit
# of aborting it the moment it starts. This is also all a dose can do for a
# contact with no onset to race (asymptomatic). Both act at the same immunity
# time, so they combine into one block, drawn once, and `leaky_waning` scales
# both by the same fraction.
function _contact_risk(rv::RingVaccination, contact)
    post = _post_exposure_efficacy(rv, contact)
    post > 0.0 || return _susceptibility_risk(rv, contact)
    effect = vaccine_effect(rv)
    label = dose_label(effect)
    vacc_t = _dose_time(label, contact)
    vacc_t === nothing && return nothing
    draw = _dose_draw(effect, contact, label)
    imm_t = _immunity_time(rv, contact, vacc_t)
    waning = leaky_waning(rv)
    static = _static_block(effect, draw)
    if static !== nothing && waning === nothing
        return Risk(event_time = imm_t, block_probability = 1 - (1 - static) * (1 - post))
    end
    return Risk(
        event_time = imm_t,
        block_probability = (rng, parent, c, state) -> begin
            leaky = draw === nothing ? 0.0 :
                blocked_probability(effect, draw, c.infection_time - vacc_t)
            retained = _retained(waning, c.infection_time - imm_t)
            1 - (1 - leaky) * (1 - post * retained)
        end
    )
end

# The block a dose gives at every exposure after its immunity, when that does not
# change over time: a number, or `nothing` where it does (waning, or protection
# that ends). A person with no draw has no such protection.
_static_block(effect, ::Nothing) = 0.0
function _static_block(effect::VaccineEffect, draw::VaccineDraw)
    effect.leaky_waning === nothing && _never_ends(draw.duration) || return nothing
    return draw.protected * draw.leaky
end
_static_block(effect, draw) = nothing

# A dose given after the exposure can still abort the infection, so long as
# immunity arrives before symptom onset. The contact then stays infected up to
# its immunity time and transmits as usual until then; after it, it transmits
# nothing (the engine's `AbortedInfection` risk source). It has no onset, and
# `resolve_transitions!` ends its clinical course at the abort time.
#
# The draw happens in the intervention phase, when the dose is recorded and
# again each time a contact already given the dose is exposed. It cannot happen
# later, because a contact's onset and clinical course are resolved together
# with its infection. The draw is made only when immunity falls between the
# exposure and onset, so a dose that cannot abort anything leaves the random
# stream untouched. The exposure is the contact's provisional infection time,
# its earliest exposure when several infectors reach it. If that exposure turns
# out not to be the infection, the engine discards the abort (see
# `abort_infection!`), and a contact that escaped it gets a fresh draw at its
# next exposure. `action_draw!` caches the draw against this exposure, so a
# continuous-time race, which settles a contact's infection before checking a
# dose already recorded against it and can then reconsider the same contact at
# the same exposure through its usual candidate discovery, does not draw twice
# for one exposure.
#
# Callers check `_maybe_positive(rv.post_exposure_efficacy)` first: the
# vaccination time comes untyped from the contact's state, so an
# unconditional call would dispatch dynamically for every vaccinated
# contact of a dose that cannot abort.
function _abort_infection!(rv::RingVaccination, contact, vacc_t, rng)
    incubation = _state_real(contact.state, :incubation_period, NaN)
    isnan(incubation) && return nothing
    is_asymptomatic(contact) && return nothing
    post = _post_exposure_efficacy(rv, contact)
    post > 0.0 || return nothing
    immunity = _immunity_time(rv, contact, vacc_t)
    exposure = contact.infection_time
    exposure < immunity < exposure + incubation || return nothing
    # The abort acts the moment immunity arrives and takes the protection the
    # dose retains then: the block `_contact_risk` applies to an exposure
    # coinciding with immunity.
    post *= _retained(leaky_waning(rv), 0.0)
    # Waning can take the retained protection to zero, and a dose that cannot
    # abort anything must not draw: the draw would never succeed and would still
    # move every later draw in the run.
    post > 0.0 || return nothing
    covered = action_draw!(contact, _action_key(rv, :abort, exposure)) do
        _covers(post, contact, rng)
    end
    covered || return nothing
    abort_infection!(contact, immunity)
    return nothing
end

# Undoes exactly what `_record_vaccination!` and `record_effect_draws!` wrote,
# leaving `ind` reading as never given this dose: `_dose_time`,
# `vaccine_efficacy`, `immunity_time`, `disease_efficacy` and the per-dose
# post-exposure efficacy all fall back to their unvaccinated defaults.
# `CapacityConstrained` keeps a running count of `_vaccinated_key` uses rather
# than rescanning for it on every call, so clearing it here only
# becomes the refund once that count is updated: its own cache's
# `_drop_withdrawn!` finds the flag gone the next time it is consulted, and
# the dose it had counted becomes available to another candidate again.
function _withdraw_dose!(rv::RingVaccination, ind)
    label = dose_label(rv)
    ind.state[_vaccinated_key(label)] = false
    ind.state[_vaccination_time_key(label)] = Inf
    delete!(ind.state, _vaccine_efficacy_key(label))
    delete!(ind.state, _vaccine_draw_key(label))
    delete!(ind.state, _immunity_time_key(label))
    delete!(ind.state, _disease_efficacy_key(label))
    _refresh_disease_protection!(ind)
    delete!(ind.state, _symptom_protection_key(label))
    _refresh_symptom_protection!(ind)
    delete!(ind.state, _post_exposure_efficacy_key(label))
    return nothing
end

# A dose given to a pending, still-uninfected member of the race is recorded
# on it before its own infection is settled, with the window assumed open
# and, for `_abort_infection!`, nothing yet to check against
# (`contact.infection_time` is still `NaN`, so it does not draw). Once the
# race settles that member's infection, this reconsiders both against the
# now-final exposure: a dose the window turns out not to cover is withdrawn
# outright, and one it does cover has its post-exposure protection
# reconsidered, which suppresses onset and the clinical transitions as a dose
# given after the exposure does.
#
# The protection derives from the recorded dose rather than from a schedule's
# clock, as `persistent_competing_risks` says, so a `Scheduled` wrapper that
# has since switched off does not withdraw it.
function on_infection_settled!(rv::RingVaccination, ind, state, rng)
    vacc_t = _dose_time(dose_label(rv), ind)
    vacc_t === nothing && return nothing
    window = action_draw!(ind, _action_key(rv, :eligibility_window)) do
        _sample_time(rv.eligibility_window, rng, ind)
    end
    if !_within_window(window, ind, vacc_t)
        _withdraw_dose!(rv, ind)
        return nothing
    end
    _maybe_positive(rv.post_exposure_efficacy) || return nothing
    _abort_infection!(rv, ind, vacc_t, rng)
    return nothing
end

# Combine the contact-side risk with the onward-infectiousness risk (acting on
# the parent). The engine's `_iter_risks` helper accepts a tuple of risks. The end of an aborted infection is not among them: the engine's
# `AbortedInfection` risk source applies it for as long as the abort is
# recorded, so it stays in force when a `Scheduled` wrapper switches this
# intervention off.
function competing_risk(rv::RingVaccination, parent, contact, state)
    return _combine_risks(_contact_risk(rv, contact), _onward_risk(rv, parent, contact))
end

# A contact with no exposure yet (a `NaN` infection time) has not exceeded any
# window, so a pre-exposure dose is always within it.
function _within_window(w, ind, vacc_t)
    return isnan(ind.infection_time) || vacc_t - ind.infection_time <= w
end

_covers(p::Real, ind, rng) = p >= 1.0 || _draw_below(rng, p)
_covers(p, ind, rng) = _draw_below(rng, sample_value(p, rng, ind))

# A dose that requires an earlier one is given only to contacts who
# received it by the time this dose falls due, so `coverage` on the later
# dose is the retention among those who had the earlier one. The check
# reads the required dose's stored time, because a vaccination such as
# `MassVaccination` records a dose as soon as it draws a time, and that
# time can fall after the later dose.
function _has_required_dose(v::AbstractVaccination, ind, vacc_t)
    return has_required_dose(required_dose(v), ind, vacc_t)
end

"""
    _validate_dose_schedule(interventions)

Check that every vaccination requiring an earlier dose is listed after the
dose it requires, and, when both are ring doses, is not scheduled to arrive
before it. The stack is applied in order, so a dose placed before the one it
requires would silently never be given. Two ring doses are timed from the
same trace, so a shorter `dose_delay` on the later dose would likewise mean
it is never given. Other schedules, and delays whose bounds cannot be read,
are checked per contact when the dose falls due.
"""
function _validate_dose_schedule(interventions)
    # Each delay is held as it was given, so a `dose_delay` carrying a
    # derivative passes through the schedule unconverted.
    given = Dict{Symbol, Any}()
    for iv in interventions
        vacc = _innermost(iv)
        vacc isa AbstractVaccination || continue
        label = dose_label(vacc)
        offset = _dose_offset(vacc)
        for req in required_dose_labels(required_dose(vacc))
            haskey(given, req) || throw(
                ArgumentError(
                    "vaccination with dose_label = :$label requires dose :$req, " *
                        "which is not given earlier in the intervention stack. " *
                        "List a dose after the dose it requires."
                )
            )
            _check_dose_order(label, req, offset, given[req])
        end
        given[label] = offset
        _warn_double_counted_efficacy(vacc)
    end
    return nothing
end

# Both ring doses are timed from the same trace, so their `dose_delay`s decide
# whether the later dose can be given at all. A delay drawn from a distribution
# is judged on its support: a dose whose latest possible delay still falls before
# the earliest possible delay of the dose it requires could never be given, and
# is rejected as a scalar one would be. Supports that merely overlap boost some
# contacts and skip the rest, which is worth a warning because the reason for the
# missing doses is otherwise invisible.
function _check_dose_order(label, req, offset, req_offset)
    bounds = _delay_bounds(offset)
    req_bounds = _delay_bounds(req_offset)
    (bounds === nothing || req_bounds === nothing) && return nothing
    lo, hi = bounds
    req_lo, req_hi = req_bounds
    hi < req_lo && throw(
        ArgumentError(
            "vaccination with dose_label = :$label requires dose :$req but is " *
                "scheduled earlier than it (a dose_delay of at most $hi days after the " *
                "trace, against at least $req_lo for dose :$req). A dose cannot be " *
                "given before the dose it requires."
        )
    )
    lo < req_hi && @warn "This dose's dose_delay $(_reaches_below(lo)), so it can " *
        "fall before dose :$req, which it requires and whose own dose_delay " *
        "$(_reaches_above(req_hi)). Contacts whose draws come out in that " *
        "order go without this dose." dose_label = label
    return nothing
end

# An unbounded support has no number worth quoting, so the warning describes it
# in words instead.
function _reaches_below(lo)
    return isfinite(lo) ? "reaches $lo days after the trace" : "has no lower bound"
end
_reaches_above(hi) = isfinite(hi) ? "can reach $hi days" : "has no upper bound"

"""Bounds `(lo, hi)` on a dose delay, or `nothing` where they cannot be read: a
dose not timed from the trace, a delay given as a function, or a distribution
that does not report its support."""
_delay_bounds(x::Real) = (x, x)
function _delay_bounds(d::Distribution)
    lo = _support_bound(minimum, d)
    hi = _support_bound(maximum, d)
    return (lo === nothing || hi === nothing) ? nothing : (lo, hi)
end
_delay_bounds(_) = nothing

# `minimum` and `maximum` are an optional part of the `Distribution` interface:
# a distribution defining neither falls through to `Base.minimum`, which
# tries to iterate it and throws a `MethodError`. Such a bound comes back as
# `nothing` and the caller makes the cautious assumption. Any other error is
# the distribution failing for its own reasons and is rethrown.
function _support_bound(f, d)
    bound = try
        f(d)
    catch err
        err isa MethodError || rethrow()
        return nothing
    end
    return bound isa Real ? bound : nothing
end

# Immunity before onset is a weaker condition than immunity before exposure, so
# a dose setting both fields blocks with `1 - (1 - e1)(1 - e2)` for any contact
# vaccinated before its exposure. That is common once isolation is leaky,
# because a contact's trace time comes from its infector's course and not from
# its own. Only the scalar forms can be checked; a function or distribution
# protection or post_exposure_efficacy is left alone.
_warn_double_counted_efficacy(::AbstractVaccination) = nothing
function _warn_double_counted_efficacy(rv::RingVaccination)
    rv.post_exposure_efficacy isa Real && rv.post_exposure_efficacy > 0.0 || return nothing
    leaky_efficacy(rv) isa Real && leaky_efficacy(rv) > 0.0 || return nothing
    @warn "RingVaccination sets both `leaky_efficacy` and `post_exposure_efficacy`, " *
        "which compose as independent risks and so over-protect any contact " *
        "vaccinated before its exposure. `post_exposure_efficacy` already " *
        "covers those contacts; set one or the other." dose_label = dose_label(rv) maxlog = 1
    return nothing
end

"""Days from the trace to this dose, as the `dose_delay` was given, or `nothing`
for a vaccination not timed from the trace. [`RingVaccination`](@ref) is the only
one timed from it."""
_dose_offset(::AbstractVaccination) = nothing
_dose_offset(rv::RingVaccination) = rv.dose_delay
