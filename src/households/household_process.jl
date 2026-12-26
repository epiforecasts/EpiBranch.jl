# ── HouseholdProcess ─────────────────────────────────────────────────
#
# A household-structured transmission model: the population is partitioned into
# households and, within a household, every infectious member can infect every
# susceptible household-mate. The time from a member's infectiousness onset to
# infectious contact with a household-mate (the contact interval, Kenah 2011)
# is drawn from `kernel`, the one required input; transmission happens only
# while the infector is infectious, the window the `progression` opens at `from`
# and closes at the earliest of the `until` states.
#
# HouseholdProcess is a structure-driven EpiBranch `TransmissionModel`: it shares
# the natural-history timeline (`progression`/`Transition`), interventions,
# attributes and observation, and brings its own continuous-time (Sellke)
# simulator and pairwise likelihood for a finite, depleting clique.

"""
    HouseholdProcess(sizes, kernel; from = nothing, until = (:recovered, :died, :isolated),
                     introductions = nothing, calendar = nothing)

Transmission within households: each infectious person infects their household
members after a random delay, provided they are still infectious by then, and
infections from outside the household arrive at a community rate. `sizes`
gives the size of each household, so there are `sum(sizes)` people in
`length(sizes)` households.

`kernel` is the within-household **contact interval**, the delay in days from
a person becoming infectious to their infecting contact with a household
member. It can be any continuous distribution on the positive reals, a function
`(infector, susceptible) -> Distribution` of the two people's numbers for
covariates, or a [`PairKernel`](@ref), which can also use the infector's
infection time and each person's attributes and history.

The natural history is a `progression` of `Transition`s attached with a
[`ModelSpec`](@ref). A latent period is
`Transition(:infectious; from = :infection, delay = …)` and the infectious
period ends with a terminal removal transition; onset, testing and the rest are
further transitions that the line list reports. `from` is the state from which
the contact interval is measured. Left as `nothing`, it is `:infectious` when a
latent period produces that state and `:infection` otherwise. `until` names
the states that end the infectious period.

`introductions` feeds the run from outside the households. An
[`IntroductionHazard`](@ref) is infection from the community: a constant rate
per person per day, a distribution of the time (in days) at which each person
would be infected from outside, or a piecewise-constant calendar schedule such
as [`Steps`](@ref) giving the daily rate directly, for example one read off
weekly incidence. To let it differ between people, households or trial arms,
give a vector with one rate, distribution or schedule per person, or a
function `j -> rate, distribution or schedule` of person `j`'s number, as the
kernel is a function of two people's numbers. Each cluster in a multi-site
trial can then have its own calendar of community incidence, for example. A
person with a zero rate is never infected from outside. These introductions
happen only until the hazard's `until` day, which must be finite. Without a
hazard, each household starts with one index case at day 0, unless
`initial_cases` is given, in which case only those people are infected at day
0. [`IntroducedCases`](@ref) infect further randomly chosen people on their
arrival days, in addition to those index cases.

`calendar`, a [`Steps`](@ref) or [`Seasonal`](@ref) schedule or a function
`t -> multiplier`, scales every contact's rate by its value on the calendar
day, as the `calendar` of a [`PairKernel`](@ref) does. It is built into the
kernel, so `kernel` must be a distribution, a function of the pair or a
`PairKernel` without a calendar of its own.

A `progression` listing `Transition(:susceptible_again; from = :recovered, delay = …)`
lets a household member be infected again once their immunity has waned: a
still-infectious household-mate, or a later community introduction, can reach
them from [`susceptible_again_time`](@ref) onward, and their earlier infection
is kept on [`Individual.episodes`](@ref Individual) rather than overwritten
(see [`close_episode!`](@ref)). Without such a step every member is infected
at most once.

!!! warning "What isolation means here"
    The only transmission this process represents is *within* a household;
    community infection enters as an `IntroductionHazard`, and there is
    no contact between households. An intervention that ends a case's
    infectious period here therefore stops them infecting their own household,
    which physically means removing them from the household: hospitalisation,
    or transfer to an isolation facility. It does **not** model self-isolation
    at home, which would leave household transmission going and, in most
    settings, increase it. Nor is there a community route for a case to be
    isolated *from* while they stay infectious to the people they live with,
    which is what self-isolation does. Representing that needs transmission
    split into a household route and a community route, so a control measure
    can cut one and leave the other; see the route windows in the
    [design notes](@ref "Several routes of transmission over a case's natural history").
    Read isolation and quarantine on this process as removal from the
    household, and choose the parameters accordingly.

Interventions on this process:

- `Isolation` removes a case from their isolation time for its `duration`,
  cutting their secondary cases; with `duration = Inf` this ends their
  infectious period. Leaky isolation multiplies the rate at which each
  household contact is infected by `post_isolation_transmission` while the
  case is isolated, which lowers their chance of infection proportionally
  less than it lowers the rate.
- `ContactTracing` treats a case's household members as their contacts;
  quarantining a traced contact stops that contact's transmission for the
  quarantine's `duration`.
  Tracing can only reach household members infected after the case's own
  course of infection is known, which in a fast-spreading household means the
  ones infected later.
- A leaky vaccine's protection, a vaccinated case's `infectiousness_efficacy`,
  and per-person susceptibility and infectiousness, reduce the rate at which
  each household contact is infected. An all-or-nothing vaccine instead fully protects its share of the
  vaccinated from their immunity date.
- `RingVaccination` and `GroupVaccination` work, including with `Scheduled`
  and `CapacityConstrained`, and a ring dose's `post_exposure_efficacy` can stop
  a household member's own infection before onset. A capacity limit is one
  budget shared by all households, renewed every `period` days of the
  outbreak. `RingVaccination`'s `eligibility_window` admits a household
  member's dose before their own infection time is known, and withdraws it
  once that infection settles and the window turns out not to cover it,
  freeing any capacity it used.
- `MassVaccination` doses every household's members before the outbreak
  starts, needing no household membership at all.
- A removal `Transition` in the progression always applies.

Limits:

- Existing protection can instead be given through `transmission_traits`, a
  [`PairKernel`](@ref), or an intervention with its own `competing_risk`.

# Example

```julia
using EpiBranch, Distributions
model = ModelSpec(HouseholdProcess([3, 4, 2], Weibull(1.5, 3.0));
    progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)])
```
"""
struct HouseholdProcess{K, I <: Tuple} <: FixedPopulationProcess
    household_of::Vector{Int}        # household_of[i] = household id of individual i
    members::Vector{Vector{Int}}     # members[h] = individual ids in household h
    kernel::K                        # within-household contact interval (required)
    from::Union{Symbol, Nothing}     # infectious-window start; nothing → derive from progression
    until::Tuple                     # removal states that close the infectious window
    introductions::I                 # IntroducedCases and IntroductionHazard
end

function HouseholdProcess(
        sizes::AbstractVector{<:Integer}, kernel;
        from = nothing,
        until = (:recovered, :died, :isolated),
        introductions = nothing,
        calendar = nothing, kwargs...
    )
    _reject_removed_keywords("HouseholdProcess", kwargs)
    all(s -> s >= 1, sizes) || throw(ArgumentError("household sizes must be ≥ 1"))
    intros = validate_introductions(introductions, sum(sizes))

    household_of = Int[]
    members = Vector{Int}[]
    id = 0
    for (h, sz) in enumerate(sizes)
        mem = Int[]
        for _ in 1:sz
            id += 1
            push!(household_of, h)
            push!(mem, id)
        end
        push!(members, mem)
    end

    return HouseholdProcess(
        household_of, members, _with_calendar(kernel, calendar), from, Tuple(until), intros
    )
end

"""
    household_sizes(model) -> Vector{Int}

The size of each household in `model`.
"""
household_sizes(m::HouseholdProcess) = length.(m.members)

"""
    household_members(model) -> Vector{Vector{Int}}

The individual ids belonging to each household in `model`, so
`household_members(model)[h]` lists the members of household `h`.
"""
household_members(m::HouseholdProcess) = m.members

introductions(m::HouseholdProcess) = m.introductions
host_count(m::HouseholdProcess) = length(m.household_of)

function _time_type(m::HouseholdProcess)
    return promote_type(_kernel_time_type(m.kernel), _external_time_type(_external_hazard(m)))
end

# A case's contacts are its household-mates, so contact tracing has a set to act
# along here (see `trace_contacts!`).
supplies_contacts(::HouseholdProcess) = true

function Base.show(io::IO, m::HouseholdProcess)
    n = length(m.household_of)
    nh = length(m.members)
    from = m.from === nothing ? "" : ", from=:$(m.from)"
    return print(
        io, "HouseholdProcess($nh households, $n individuals, ",
        "kernel=$(m.kernel isa Distribution ? nameof(typeof(m.kernel)) : "Function")",
        from,
        community_hazard_active(_external_hazard(m)) ? ", introductions=$(m.introductions))" : ")"
    )
end
