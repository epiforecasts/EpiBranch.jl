# ── HomogeneousProcess ───────────────────────────────────────────────
#
# A homogeneously-mixing closed population of fixed size N: every infectious
# individual exerts the same force of infection on every susceptible, so the
# outbreak depletes a finite population with no structure beyond its size. It
# runs on the continuous-time race as mass action (`MassAction`), every pair
# meeting at β/N, which reproduces the exact stochastic SIR final-size law and
# yields infection times, not just the final size. It describes the transmission
# alone: the natural history (progression), interventions, attributes and
# observation are composed onto it with a `ModelSpec`, and the infectious window
# is resolved from that progression when the model is simulated.

"""
    HomogeneousProcess(; transmission_rate, population, calendar = nothing,
                       introductions = nothing,
                       from = nothing, until = (:recovered, :died, :isolated))

A closed population of individuals that mix homogeneously, given as
`population = Population(n)` or as `population_size = n`:
every infectious person exerts the same force of infection on every susceptible.
It is simulated in continuous time as mass action, every pair meeting at the
same rate, which reproduces the exact stochastic SIR final-size law.
Transmission is the per-infective rate `transmission_rate` (β, so β/N to each
susceptible).

`calendar`, a [`Steps`](@ref) or [`Seasonal`](@ref) schedule or a function
`t -> multiplier`, scales β by its value on each calendar day, for a lockdown
or a seasonal rate. With a calendar, contacts are still drawn exactly, from
the schedule's integrated hazard. `Steps` and `Seasonal` have a known largest
value, so the route keeps sampling at a bound, at a cost per contact. A
function has none; every member of the population is sampled directly
instead, which costs O(N) per case.

`introductions` feeds the run from outside: an [`IntroducedCases`](@ref), an
[`IntroductionHazard`](@ref), or a tuple of both. With a hazard in force, the
`n_initial` index cases are not placed; see [`IntroductionHazard`](@ref).

The natural history comes from the `progression` of a [`ModelSpec`](@ref),
as for a [`BranchingProcess`](@ref). With only a recovery step,
`Transition(:recovered; rate = γ, terminal = true)`, this is an SIR model;
adding a latent period (a step to `:infectious`) makes it SEIR. Further steps
(onset, hospitalisation, death) appear in the line list.

- `from`: the state at which a case becomes infectious. Left as `nothing`, it
  is `:infectious` when the progression has a latent period, otherwise
  `:infection`.
- `until`: the states that end infectiousness, by default
  `(:recovered, :died, :isolated)`.

Interventions attach through two seams. An intervention that removes a case from
transmission, such as `Isolation`, shortens its infectious window and curtails
spread; one whose effect is a per-contact block, such as a leaky isolation or a
vaccine's protection, is resolved against each contact a pair makes, and a
blocked contact leaves the pair to meet again, so blocking a fraction of the
contacts thins the force of infection by the same fraction. Per-individual
susceptibility and infectiousness reach that thinning directly: they scale the
rate at which each pair meets. `MassVaccination` doses the whole population
upfront, and `GroupVaccination` finds a case's group through its `group_key`
rather than through a contact, so both apply here. `ContactTracing` and
`RingVaccination` act on the contacts each case drew inside its infectious
window. Control expressed as a removal `Transition` in the progression always
applies.

The population is simulated until extinction or `max_time`, whichever comes
first; with `max_time`, individuals whose infection would fall later stay
uninfected. The `max_cases` and `max_generations` keyword shortcuts default to
off here. A run continues to extinction or `max_time` unless an explicit
value or a `stopping_rules` entry sets a cap. This holds for the
structure-driven models generally.

A run costs about one draw per contact made inside an infectious window. A
window that never closes, as in an SI model with no removal transition, makes
each case contact every member, so such a run costs O(N) per case unless
`max_time` bounds it.

# Example

```julia
using EpiBranch, Distributions
model = ModelSpec(
    HomogeneousProcess(; transmission_rate = 2.0, population_size = 3000);
    progression = [Transition(:recovered; from = :infection, rate = 1.0, terminal = true)])
state = simulate(model; n_initial = 5)
```
"""
struct HomogeneousProcess{T <: Real, R <: Real, C, I <: Tuple, N} <: FixedPopulationProcess
    population_size::Int
    transmission_rate::R            # β
    calendar::C                    # nothing, or a schedule scaling β
    introductions::I               # IntroducedCases and IntroductionHazard
    window::InfectiousWindow{N}
end

function HomogeneousProcess(;
        transmission_rate,
        population = NoPopulation(),
        population_size = NoPopulation(),
        calendar = nothing,
        introductions = nothing,
        from = nothing,
        until = (:recovered, :died, :isolated)
    )
    pop = _single_population(_closed_population(population, population_size), "HomogeneousProcess")
    rate = _prepared_transmission_rate(transmission_rate)
    intros = validate_introductions(introductions, pop.size)
    T = promote_type(typeof(rate), _rate_time_type(calendar), _external_time_type(_hazard_rate(intros)))
    window = InfectiousWindow(from, until)
    return HomogeneousProcess{T, typeof(rate), typeof(calendar), typeof(intros), length(window.until)}(
        pop.size, rate, calendar, intros, window
    )
end

function _prepared_transmission_rate(β::Real)
    (isfinite(β) && β >= 0) || throw(
        ArgumentError("transmission_rate must be a finite, non-negative number (β ≥ 0)")
    )
    # Keep β at whatever real type it comes in as — a dual under automatic
    # differentiation — so a gradient with respect to β flows into the infection
    # times.
    return float(β)
end
function _prepared_transmission_rate(schedule)
    throw(
        ArgumentError(
            "transmission_rate must be a number; give a schedule of β as `calendar`, " *
                "a multiplier of it"
        )
    )
end

# A calendar's timing type, where one is declared (`Steps`, `Seasonal`); a plain
# function declares none, so its contacts are timed in `Float64`.
_rate_time_type(β::Real) = typeof(β)
_rate_time_type(s::Steps{T}) where {T} = T
_rate_time_type(s::Seasonal{T}) where {T} = T
_rate_time_type(schedule) = Float64

introductions(m::HomogeneousProcess) = m.introductions

population_size(m::HomogeneousProcess) = m.population_size

# The state's timing type follows β's type, so a dual β makes `Individual{Dual}`
# members and gradients flow through the contact times.
_time_type(::HomogeneousProcess{T}) where {T} = T

function Base.show(io::IO, m::HomogeneousProcess)
    β = round(m.transmission_rate; digits = 4)
    from = m.window.from === nothing ? "" : ", from=:$(m.window.from)"
    return print(io, "HomogeneousProcess(population_size=$(m.population_size), β=$β", from, ")")
end

"""
    simulate_once(model::HomogeneousProcess, sim_opts; interventions, attributes,
                  progression, observation, recorder, rng)

Simulate the homogeneous population on the continuous-time race, as mass action
among its members (`MassAction`), with the modelling layers supplied by the
caller (a bare process, or a `ModelSpec`). The infectious window's `from` state
is resolved here from the composed `progression`.
"""
function simulate_once(
        model::HomogeneousProcess, sim_opts::SimOpts; layers...
    )
    # Homogeneous mixing is mass action with a single group: every pair meets at
    # β/N, scaled by the two members' infectiousness and susceptibility.
    β = model.transmission_rate
    N = model.population_size
    return _simulate_mass_action(
        model, sim_opts, (), (_, _) -> β / N, model.calendar; layers...
    )
end

"""
    _simulate_mass_action(model, sim_opts, mixing_by, rate, calendar;
                          interventions, attributes, progression, observation,
                          recorder, rng)

The race shared by the models that simulate as mass action among
the members of `population(model)` (`HomogeneousProcess`, `MixingProcess`). The
model supplies only how members are grouped (`mixing_by`), the pairwise `rate`
and the `calendar`; `new_state` and `transmission_risks` still dispatch on the
concrete model type.
"""
function _simulate_mass_action(
        model::FixedPopulationProcess, sim_opts::SimOpts, mixing_by, rate, calendar;
        interventions, attributes, progression, observation, recorder, rng
    )
    n_initial = sim_opts.n_initial
    pop = population(model)
    N = total_size(pop)::Int
    chosen = sim_opts.initial_cases
    if chosen === nothing
        n_initial >= 0 || throw(ArgumentError("n_initial must be ≥ 0"))
        n_initial <= N ||
            throw(ArgumentError("n_initial cannot exceed population_size"))
    end

    from = resolved_from(model, progression)

    state = new_state(model, progression, attributes, rng; interventions)
    state.scratch[:_mixing_by] = mixing_by
    add_individuals!(
        state, N, interventions;
        setup = (ind, i) -> nothing, assign = _group_assignment(pop, mixing_by)
    )

    hazard, until = _external_hazard(model), _community_end(model)
    check_finite_community_end(hazard, until)

    members = 1:N
    mass_action = MassAction(state, members; mixing_by, rate, calendar, from)
    route = any(_reads_contacts, interventions) ? _RecordedContacts(mass_action) : mass_action
    # Infections can only be added to a `Float64` run stopped by `max_time`.
    route isa _RecordedContacts && _timetype(state) === Float64 &&
        isfinite(_max_time(sim_opts)) && _start_trace_log!(state)
    sellke_race!(
        state, members, rng, sim_opts;
        seed! = (best, m, r) -> begin
            seed_candidates!(best, m, state, hazard, until, r, chosen) do b, _, rr
                b[_distinct_draw(rr, N, n_initial)] .= 0
            end
            seed_observed_cases!(best, sim_opts)
        end,
        introduction = _race_introduction(model),
        arrivals = introduction_arrivals(model, sim_opts, rng), seeded = chosen,
        introduced = _find_introduction(IntroducedCases, model),
        targets = route,
        contacts = _recorded_contacts(route),
        from = from, until = model.window.until, interventions,
        risks = transmission_risks(model), recorder
    )

    apply_observation!(observation, state, rng)
    return state
end

supplies_contacts(::HomogeneousProcess) = true

# ── Deriving the infectious window from a progression ────────────────
# Shared by the structure-driven models: the infectious window's `from` state is
# read from the composed progression when the model is simulated.

"""
    infectious_from(progression) -> Symbol

The state a case's infectious window opens at, derived from `progression`:
`:infectious` when the progression produces it (a latent period), otherwise
`:infection`. A model whose window `from` can override the derivation uses
`resolved_from(model, progression)`, which reads that first and falls back to
this only when it is `nothing`.
"""
function infectious_from(progression)
    return any(t -> :infectious in produced_states(t), progression) ? :infectious : :infection
end
