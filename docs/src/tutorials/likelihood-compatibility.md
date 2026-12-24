# Likelihood compatibility

The network and household infection likelihoods condition on infection times,
the start and end of each infectious period, which cases were index cases, and
the contact structure, and sum over the possible infectors. They do not include
the probability of the clinical timeline, of who received an intervention, of
population characteristics or of observation. [`progression_loglik`](@ref)
gives the clinical-timeline term separately; the others have no likelihood
function in the package.

`loglikelihood(data, spec)` refuses a model part unless it is declared
compatible with these likelihoods. The built-in parts declare:

| Model part | Fitted exactly by the infection likelihood |
|---|---|
| `clinical_presentation`, no population characteristics | yes |
| Other population characteristics (`demographics`, `groups`, `transmission_traits`, `vaccine_acceptance`, and your own functions) | no, unless declared |
| `Transition`, `Reporting`, `Hospitalisation`, `Recovery`, `Death` | yes |
| `Testing` | the infection likelihood yes; `progression_loglik` has no term for `Testing` |
| `Isolation` | yes, complete or leaky |
| `ContactTracing` with `Quarantine`, `FlagOnly` or `RecordOnly` | yes |
| `MassVaccination`, `GroupVaccination` | only with the default `dose_label` and a fixed (numeric) `leaky_efficacy`. An `infectiousness_efficacy` is taken only as a number |
| `RingVaccination` | only with the default `dose_label`, a fixed (numeric) `leaky_efficacy`, and no `post_exposure_efficacy`. An `infectiousness_efficacy` is taken only as a number |
| `Scheduled`, `CapacityConstrained` | as the intervention they hold |
| Interventions and transitions of your own | no, unless declared |

Removal from transmission, whether complete or only a reduction such as leaky
isolation, is represented by the recorded removal stretches; see [Removals
that only reduce transmission](@ref) below for the fraction a leaky one
blocks. A susceptibility multiplier is declared through
`susceptibility_components` (below); other effects on the rate of infection
are not recorded in the infection data.

A part of your own that only changes the infectious period can declare itself
compatible:

```julia
EpiBranch.infection_likelihood_compatible(::MyWindowRemoval) = true
```

Its `infectious_removal_time` method must describe the removal used in
simulation. The same declaration is available for custom clinical transitions
and for population characteristics written as types. Unknown population
characteristic functions are refused, to be safe. Declaring compatibility
promises that the part's only effects on the rate of infection are those the
recorded infectious periods represent; the package does not inspect what your
functions do.

For other effects, extract the infection data and call
`pairwise_surv_loglik(effective_kernel, data; external_hazard)` directly. The
contact-interval distribution you pass must represent the full rate of
transmission between each pair, including any per-person or intervention
effects, and the external hazard must represent introductions from outside.
This route can still be differentiated with respect to the kernel's
parameters. Extracting the data does not check that a bare contact interval
reproduces the full model.

## Susceptibility effects

A part that changes how susceptible a person is, such as a vaccination, enters
the likelihood through [`EpiBranch.susceptibility_components`](@ref). It is
asked about each susceptible person, given as a [`LayerHost`](@ref) that reads
the infection data's `host_times`, and returns `nothing` when it leaves that
person's rate of infection unchanged. Otherwise it returns `weight => modifier`
pairs, each modifier an [`EpiBranch.HazardScaling`](@ref) that multiplies every
rate of infection the person faces by a factor from a given time on, or
`nothing` for no change. The person's contribution to the likelihood is the
mixture over these components, with the escape from all of their possible
infectors inside each one. A property drawn once per person and never observed,
such as whether the vaccine protects a vaccinee, then applies to all of that person's
exposures together.

`VaccineEffect` gives the components of a protected person: a hazard scaling
from their immunity time, with their leaky efficacy and the duration of their
protection each over its law (a number is one value, a discrete law a component
for each value, and a continuous law is integrated over by quadrature, which
ForwardDiff can differentiate). With `all_or_nothing_efficacy < 1` each weight is
multiplied by that share and a component `1 - all_or_nothing_efficacy => nothing`
is added. `all_or_nothing_efficacy = e` with `leaky_efficacy = 1` is then an
all-or-nothing vaccine. A function has no law to integrate, so the likelihood
refuses it and says to pass a `Distribution`. Every
`AbstractVaccination` answers with its effect's components, and an effect of your
own with a method for its type (see [A custom vaccine effect](@ref)). An intervention of your
own declares its effect the same way, next to the `competing_risk` that applies
it in simulation, and names the per-person times it reads with
[`EpiBranch.susceptibility_host_times`](@ref):

```julia
struct Prophylaxis <: EpiBranch.AbstractIntervention
    reduction::Float64
end

function EpiBranch.susceptibility_components(p::Prophylaxis, host)
    t = get(host.state, :prophylaxis_time, Inf)
    isfinite(t) || return nothing
    return (1 => EpiBranch.HazardScaling(t, 1 - p.reduction),)
end
EpiBranch.susceptibility_host_times(::Prophylaxis) = (:prophylaxis_time,)
EpiBranch.infection_likelihood_compatible(::Prophylaxis) = true
```

`household_infections` and `network_infections` then record
`:prophylaxis_time` for every person, and `loglikelihood(data, spec)` evaluates
the effect. The same object, or any other effect, can be passed to
`pairwise_surv_loglik(kernel, data; susceptibility = effect)` directly, which
is how a candidate protection is evaluated when fitting.

## Removals that end and resume

A removal that takes a person out of transmission for a stretch and then lets
them back leaves them infectious on both sides of that stretch. The infectious
period has one end and cannot reopen, so such a removal leaves it alone and
blocks each contact over its own stretches instead, through `competing_risk`.
For the likelihood to agree with the simulation it has to remove the same
stretches from each pair's exposure, so it reads them from the infection data's
`host_times`.

Record each stretch with [`EpiBranch.record_removal!`](@ref EpiBranch.record_removal!)
and name the key you recorded it under with
[`EpiBranch.removal_gap_host_times`](@ref EpiBranch.removal_gap_host_times):

```julia
struct Shielding <: EpiBranch.AbstractIntervention
    duration::Float64
end
const SHIELDING_STRETCHES = :shielding_stretches

function EpiBranch.resolve_individual!(s::Shielding, ind, state)
    t = EpiBranch.onset_time(ind)
    isfinite(t) || return nothing
    EpiBranch.record_removal!(ind, t, t + s.duration; key = SHIELDING_STRETCHES)
    return nothing
end

function EpiBranch.competing_risk(::Shielding, parent, contact, state)
    stretches = EpiBranch.removal_stretches(parent, SHIELDING_STRETCHES)
    isempty(stretches) && return nothing
    return Tuple(
        EpiBranch.Risk(event_time = a, block_probability = 1.0, release_time = b)
            for (a, b) in stretches
    )
end

EpiBranch.removal_gap_host_times(::Shielding) = (SHIELDING_STRETCHES,)
EpiBranch.binding_release(::Shielding) = true
EpiBranch.infection_likelihood_compatible(::Shielding) = true
```

`household_infections` and `network_infections` then record the key and merge
it with every other removal's stretches, and `loglikelihood(data, spec)` leaves
out exactly the days the simulation blocked.

`EpiBranch.binding_release` lets the continuous-time models read the release.
Leaving it out is unsafe where a pair's contact interval allows unboundedly
many contacts within the window, as a truncated generation interval does: one
part that has not declared it stops the simulation reading any release for
that pair, and a model that ran without this intervention then stops with an
error with it. Under an unbounded contact interval leaving it out changes
nothing, so the failure appears only on the models where it matters most.

A removal that sometimes never lets its person back should also define
[`infectious_removal_time`](@ref EpiBranch.infectious_removal_time), returning
the start of such a removal as the built-in interventions do. Its default is
`Inf`, which leaves the infectious period ending with the natural history, and
the likelihood then ends the exposure at the start of the stretch, matching
what the simulation blocked. The continuous-time models read a `Risk`'s
`release_time` only from a part that declares `binding_release`, because
`competing_risk` reads the current state and a block that looks certain at one
proposal may have ended by the next. Recorded stretches are only ever added
to, so their releases are binding. A block that comes and goes with the state,
such as a ward that reopens, is not, and the simulation stops with an error
instead of ending a pair whose contacts could still transmit.

A release can still be revised once something that was not known when it was
recorded settles: [`EpiBranch.revise_removal!`](@ref EpiBranch.revise_removal!)
changes the release of the entry the handle
[`record_removal!`](@ref EpiBranch.record_removal!) returned names, shortening
or lengthening the stretch, and
[`EpiBranch.withdraw_removal!`](@ref EpiBranch.withdraw_removal!) undoes it
outright. `binding_release`'s promise still holds so long as the revision
happens before anything reads the old release, such as in
[`on_infection_settled!`](@ref EpiBranch.on_infection_settled!), called the
moment a case's own infection is fixed and before it has made any
transmissions of its own. [Releasing a quarantine early](@ref) works through
this for a quarantine a negative test can end sooner than its recorded
duration.

!!! warning "Name the key, or the likelihood stops with an error"
    A removal that declares `infection_likelihood_compatible` must name its key
    with `removal_gap_host_times`, or withdraw it on purpose with
    [`removal_gap_host_times_withdrawn`](@ref
    EpiBranch.removal_gap_host_times_withdrawn). `household_infections` and
    `network_infections` throw for a key that any recorded stretch releases
    and that neither names, since that stretch would otherwise drop out of the
    infection layer with no sign that the fit now covers more exposure than
    the simulation gave it.

The one part for which naming no key is right is one that holds another
intervention and can withdraw its block partway through a recorded stretch: a
[`Scheduled`](@ref) that can end, through an `end_time` or a `start_after`
trigger that can lapse, does that, and declares the keys it withdraws through
`removal_gap_host_times_withdrawn` rather than leaving them silently unnamed.
`InterventionWrapper` already defines a default for that trait, withdrawing
whatever the intervention it holds would otherwise have named whenever the
wrapper itself names nothing, so a wrapper of your own that forwards nothing
need not repeat the declaration. `InterventionWrapper` also
narrows the infectious period to the first removal, but only when the
intervention it holds never releases anyone by itself. One that does, such as an
`Isolation` or `Quarantine` with a finite `duration`, stays a per-contact
competing risk, which checks the wrapper's on/off condition again at every
contact. That narrowing belongs to the wrapping type and is not passed to plain interventions, whose default
`infectious_removal_time` is `Inf`.

## Removals that only reduce transmission

A removal that only reduces transmission rather than stopping it, such as
leaky isolation, blocks a fraction of the hazard over its stretches instead of
all of it. The same shape as `Shielding` above, but with a
`block_probability` of its own and a reduced, rather than certain, risk:

```julia
struct PartialShielding <: EpiBranch.AbstractIntervention
    duration::Float64
    block_probability::Float64
end
const PARTIAL_SHIELDING_STRETCHES = :partial_shielding_stretches

function EpiBranch.resolve_individual!(s::PartialShielding, ind, state)
    t = EpiBranch.onset_time(ind)
    isfinite(t) || return nothing
    EpiBranch.record_removal!(ind, t, t + s.duration; key = PARTIAL_SHIELDING_STRETCHES)
    return nothing
end

function EpiBranch.competing_risk(s::PartialShielding, parent, contact, state)
    stretches = EpiBranch.removal_stretches(parent, PARTIAL_SHIELDING_STRETCHES)
    isempty(stretches) && return nothing
    return Tuple(
        EpiBranch.Risk(event_time = a, block_probability = s.block_probability, release_time = b)
            for (a, b) in stretches
    )
end

EpiBranch.removal_gap_host_times(::PartialShielding) = (PARTIAL_SHIELDING_STRETCHES,)
EpiBranch.removal_block_probability(s::PartialShielding) = s.block_probability
EpiBranch.infection_likelihood_compatible(::PartialShielding) = true
```

Name the fraction with
[`EpiBranch.removal_block_probability`](@ref EpiBranch.removal_block_probability),
`1` by default for a removal that stops transmission outright. The likelihood
then scales the hazard over the recorded stretch by this fraction instead of
excluding it, and the hazard of an infection that falls inside one picks up
the log of the fraction that got through, rather than ruling that infector out
as a complete removal's stretch does. `household_offspring` weights each
recorded stretch by the same fraction when it works out a case's
community-infectious person-time, so a leaky removal only partly cuts that
time. Two components recording a leaky removal under the same key must agree
on this fraction; give each its own key otherwise, as `Isolation` does
(`:_leaky_removal_stretches`, apart from the perfect `:_isolation_stretches`
and the shared `:_removal_stretches`).

