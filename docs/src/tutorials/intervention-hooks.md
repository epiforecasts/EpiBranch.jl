# Intervention hooks reference

This page holds the details of how the hooks behave on the models that simulate a fixed population in continuous time, and how contact events are recorded.

## Continuous-time models: further details

These points concern the network, household, homogeneous and mixing models, which
simulate a fixed population in continuous time (see [Hooks by
model](@ref)).

- **Susceptibility and infectiousness.** These are fixed properties of the two
  people rather than events at a time, so the models build them into the
  timing of contacts: a multiplier `m` turns a pair's contact-interval survival
  `S(t)` into `S(t)^m`, and the rate of introductions from outside is scaled
  the same way. A multiplier of 0 never transmits and draws nothing. A fixed
  proportional effect can use these per-person values, or an adjusted
  contact-interval distribution, instead of a risk, which avoids drawing
  contacts only to block them.
- **Blocked contacts need an end to the infectious period.** After a contact is
  blocked, the next contact of the pair is drawn later in the same window,
  which needs the window's remaining cumulative rate to be finite. A model
  stops with an `ArgumentError` when the contact-interval survival is zero at
  the end of the window: an unbounded window with an exponential contact
  interval, or a bounded contact interval that ends inside the window. This
  happens even for a risk that might later let
  infection through, since the simulation cannot tell from a risk function
  whether contacts will ever stop. Give the infectious or introduction window a
  finite end with nonzero contact-interval survival at that end, or express a
  fixed protection through the per-person values or the contact interval. A
  `Dirac` contact interval has no contact after its single time and needs
  nothing more. Accuracy still depends on how the contact interval computes its
  survival: one computed as `1 - cdf` loses precision in the tail when the CDF
  rounds to one.
- **Introductions from outside.** On a model with an `IntroductionHazard`, an
  introduction is put to the risks acting on the person introduced: their
  susceptibility, a vaccine's protection, a risk of your own. Isolation and
  quarantine do not remove an outside source. An introduction has no infector,
  so the person introduced stands in for one; return `nothing` from your risk
  when `parent === contact` (the same person) if it reads properties an
  outside source cannot have.
- **Choosing routes.** [`EpiBranch.risk_applies`](@ref) chooses which routes an
  intervention's risk acts on. It receives the route window, or `nothing` for
  an introduction from outside. Its default `true` keeps vaccine protection on
  every route. Isolation and contact tracing reach every route, `OnRoutes` narrows an
  intervention to the routes it names, and `Scheduled` and
  `CapacityConstrained` pass the question on to the intervention they hold.
  An intervention of your own can choose any set of routes, for example only
  the routes of one name:

  ```julia
  EpiBranch.risk_applies(::MyLeakyQuarantine, route) =
      route !== nothing && route.name === :community
  ```

  A branching process asks the same of each infectiousness window; a model written against `generate_offspring`
  or `contacts_of` applies every risk to every contact. Risks from the model
  itself and per-person multipliers apply on every route.
- **Permanent blocks.** [`EpiBranch.standing_block`](@ref) tells a
  continuous-time model that a certain block of yours, once in force for a
  pair, never ends, so it can stop proposing contacts for that pair instead of
  drawing again towards an answer it already has. The `Risk` you return cannot
  say this, because `competing_risk` reads the current state: a block that is
  certain at one proposal may have ended by the next, and both cases return
  the same numbers. Declare it only when the block is permanent. A window with
  no end needs the declaration for the simulation to finish, and without it a
  certain block raises an `ArgumentError` instead of quietly dropping
  transmission that could still happen.

  ```julia
  EpiBranch.standing_block(::MyClosedWard) = true
  ```

  A wrapper of your own that can lift a block, such as a seasonal closure
  subtyping [`EpiBranch.InterventionWrapper`](@ref), declares
  `EpiBranch.may_lapse(::MySeasonalClosure) = true`. Otherwise it inherits
  `standing_block` from the intervention it wraps, and the race may stop
  proposing contacts for a pair although the block will later lift.

  Dropping the pair leaves the infection outcome unchanged, and tracing and
  ring construction read who is in contact with whom, not these proposals. It
  does lose the later contact *events* on that pair: an output counting them
  (exposures a vaccine averted, say, or effort spent on contacts who were not
  infected) needs the draws that would otherwise be skipped. See [Recording
  every contact event](@ref).

- **Contacts that never happened.** [`EpiBranch.prevents_contact`](@ref) says
  whether an infection your risk blocks was a contact at all. A mask or a
  partly effective vaccine stops the infection while people still meet, so
  the blocked contact stays in the outbreak: [`contacts`](@ref) lists it and
  tracing can reach it. A ward closure or isolation in hospital stops the
  meeting itself, so there is no contact to list or trace. The default,
  `false`, keeps the contact; declare `true` for a measure that stops the meeting.

  ```julia
  EpiBranch.prevents_contact(::MyClosedWard) = true
  ```

  The branching process and a model written against `contacts_of` take such a
  contact back out of the infector's contacts, and a model over a fixed
  population does not offer it to a [`ContactRecorder`](@ref). Where several
  sources block the same contact, it is dropped if any of those that prevent
  contact blocks it, whichever is first in the stack. A contact that falls
  after an infector's isolation is dropped before tracing reaches it; a
  block that is only a probability, or that starts later, is decided when the
  race reaches the contact, so tracing may already have followed up a contact
  that is then dropped. The built-in [`Isolation`](@ref) and
  [`Quarantine`](@ref) default to `true` and take `prevents_contact` as a
  keyword, so `Isolation(...; prevents_contact = false)` is isolation at home.

## Recording every contact event

A continuous-time model stops proposing contacts for a pair once a
[`EpiBranch.standing_block`](@ref) has settled it for good. The transmission
outcome is unchanged and the two people stay in each other's contacts for
tracing and ring construction. The later contact *events* between them are
lost, though, and an output built to count them needs those draws back.

A [`ContactRecorder`](@ref), passed as the `recorder` of a `ModelSpec`, does
this, through one method:
[`records_contacts`](@ref EpiBranch.records_contacts)`(recorder, parent, contact, state, t)`
says whether the recorder wants the simulation to keep drawing this pair after
a *permanent* block. It is asked about every proposal a risk blocks, not only
ones certain to recur, with `t` the time of that proposal, so a recorder can
log each one; only its answer for a proposal whose block is permanent decides
whether that pair's draws continue. The default [`NoContactRecorder`](@ref)
answers `false` for every pair, so a model with no recorder drops a
permanently-blocked pair at no extra cost.

To get just the missing rows in [`contacts`](@ref) — a household member or
network neighbour exposed but uninfected — attach the built-in
[`ExposedContactRecorder`](@ref) instead of writing your own.

A sketch of a recorder that wants the whole stream of blocked proposals on a
permanently-blocked pair, not just the one that would end it:

```julia
struct CountingRecorder <: ContactRecorder
    events::Vector{NTuple{3, Float64}}  # (parent_id, contact_id, t)
end
CountingRecorder() = CountingRecorder(NTuple{3, Float64}[])

function EpiBranch.records_contacts(r::CountingRecorder, parent, contact, state, t)
    push!(r.events, (parent.id, contact.id, t))
    return true
end
```

Usage: `rec = CountingRecorder()`, then
`ModelSpec(HouseholdProcess(...); recorder = rec)`. Every blocked proposal is
logged, and answering `true` for a permanent block keeps the simulation
drawing that pair, so `rec.events` ends up with every contact event of every
such pair.

Answering `true` for a permanent block restricts which models can run: drawing
again puts the pair back under the rule for blocked contacts above, so a model
whose window never ends is refused, as if the block had never been declared
permanent.

