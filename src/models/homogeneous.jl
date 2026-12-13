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
    HomogeneousProcess(; transmission_rate, population,
                       from = nothing, until = (:recovered, :died, :isolated))

A closed population of individuals that mix homogeneously, given as
`population = Population(n)` or as `population_size = n`:
every infectious person exerts the same force of infection on every susceptible.
It is simulated in continuous time as mass action, every pair meeting at the
same rate, which reproduces the exact stochastic SIR final-size law.
Transmission is the per-infective rate `transmission_rate` (β, so β/N to each
susceptible).

`transmission_rate` is a fixed β by default, but it may also be a calendar
schedule ([`Steps`](@ref), [`Seasonal`](@ref), or a callable
`t -> β(t)`) giving β as a function of calendar day, for a lockdown or a
seasonal rate. With a schedule, contacts are still drawn exactly, from the
schedule's integrated hazard. `Steps` and `Seasonal` have a known largest
value, so the route keeps sampling at a bound, at a cost per contact. A
callable has none; every member of the population is sampled directly
instead, which costs O(N) per case.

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
window, as they do on a network. Control expressed as a removal `Transition` in the
progression always applies.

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
struct HomogeneousProcess{T <: Real, R} <: FixedPopulationProcess
    population_size::Int
    transmission_rate::R            # β, fixed or a calendar schedule
    from::Union{Symbol, Nothing}   # infectious-window start; nothing → derive
    until::Tuple                   # removal states that close the infectious window
end

function HomogeneousProcess(;
        transmission_rate,
        population = NoPopulation(),
        population_size = NoPopulation(),
        from = nothing,
        until = (:recovered, :died, :isolated)
    )
    pop = _single_population(_closed_population(population, population_size), "HomogeneousProcess")
    rate = _prepared_transmission_rate(transmission_rate)
    T = _rate_time_type(rate)
    return HomogeneousProcess{T, typeof(rate)}(
        pop.size, rate, from, Tuple(until)
    )
end

# A fixed β is validated and floated; a calendar schedule validates
# itself when it is built (`Steps`'s own values, say), so nothing further is
# checked here.
function _prepared_transmission_rate(β::Real)
    (isfinite(β) && β >= 0) || throw(
        ArgumentError(
            "transmission_rate must be a finite, non-negative number (β ≥ 0), " *
                "or a calendar schedule (a `Steps`, a `Seasonal`, or a function of time)"
        )
    )
    # Keep β at whatever real type it comes in as — a dual under automatic
    # differentiation — so a gradient with respect to β flows into the infection
    # times.
    return float(β)
end
_prepared_transmission_rate(schedule) = schedule

# A rate's timing type: a fixed β's own type, or a schedule's, where one is
# declared (`Steps`, `Seasonal`); a plain callable declares none, so its
# contacts are timed in `Float64`.
_rate_time_type(β::Real) = typeof(β)
_rate_time_type(s::Steps{T}) where {T} = T
_rate_time_type(s::Seasonal{T}) where {T} = T
_rate_time_type(schedule) = Float64

# The mass-action route's own rate and calendar for β: a fixed β is the route's
# rate, with no calendar; a schedule stands for β itself, so the route samples
# at a constant 1/N and reads β(t) off the schedule.
_homogeneous_rate(β::Real, N) = (_, _) -> β / N
_homogeneous_rate(schedule, N) = (_, _) -> 1 / N
_homogeneous_calendar(::Real) = nothing
_homogeneous_calendar(schedule) = schedule

population_size(m::HomogeneousProcess) = m.population_size

# The state's timing type follows β's type, so a dual β makes `Individual{Dual}`
# members and gradients flow through the contact times.
_time_type(::HomogeneousProcess{T}) where {T} = T

function Base.show(io::IO, m::HomogeneousProcess)
    β = m.transmission_rate isa AbstractFloat ?
        round(m.transmission_rate; digits = 4) : m.transmission_rate
    from = m.from === nothing ? "" : ", from=:$(m.from)"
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
    # β/N, scaled by the two members' infectiousness and susceptibility. A
    # schedule stands for β itself, so the route's own rate is just 1/N and the
    # schedule supplies the calendar day's value.
    β = model.transmission_rate
    N = model.population_size
    return _simulate_mass_action(
        model, sim_opts, (), _homogeneous_rate(β, N), _homogeneous_calendar(β);
        layers...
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
        model, sim_opts::SimOpts, mixing_by, rate, calendar;
        interventions, attributes, progression, observation, recorder, rng
    )
    n_initial = sim_opts.n_initial
    pop = population(model)
    N = total_size(pop)::Int
    chosen = sim_opts.initial_cases
    if chosen === nothing
        n_initial >= 1 || throw(ArgumentError("n_initial must be ≥ 1"))
        n_initial <= N ||
            throw(ArgumentError("n_initial cannot exceed population_size"))
    end

    from = something(model.from, infectious_from(progression))

    state = new_state(model, progression, attributes, rng; interventions)
    state.scratch[:_mixing_by] = mixing_by
    add_individuals!(
        state, N, interventions;
        setup = (ind, i) -> nothing, assign = _group_assignment(pop, mixing_by)
    )

    members = 1:N
    route = MassAction(
        state, members; mixing_by, rate, calendar, from,
        keep_contacts = _reads_contacts(interventions)
    )
    sellke_race!(
        state, members, rng, sim_opts;
        seed! = (best, m, r) -> if chosen === nothing
            best[_distinct_draw(r, N, n_initial)] .= 0
        else
            seed_initial_cases!(best, m, chosen)
        end,
        targets = route,
        contacts = route.kept === nothing ? nothing : (id, _) -> kept_contacts(route, id),
        from = from, until = model.until, interventions,
        risks = transmission_risks(model), recorder
    )

    apply_observation!(observation, state, rng)
    return state
end

supplies_contacts(::HomogeneousProcess) = true

# Whether an intervention traces or acts on a case's contacts, so that the
# route has to keep them.
_reads_contacts(interventions) = any(
    iv -> traces_contacts(iv) || (proposes_actions(iv) && needs_contacts(iv)), interventions
)

# ── Deriving the infectious window from a progression ────────────────
# Shared by the structure-driven models: the infectious window's `from` state is
# read from the composed progression when the model is simulated.

"""
    infectious_from(progression) -> Symbol

The state a case's infectious window opens at, derived from `progression`:
`:infectious` when the progression produces it (a latent period), otherwise
`:infection`. A model whose `from` field can override the derivation reads
that first and falls back to this only when it is `nothing`, as
`something(model.from, infectious_from(progression))`.
"""
function infectious_from(progression)
    return any(t -> :infectious in produced_states(t), progression) ? :infectious : :infection
end
