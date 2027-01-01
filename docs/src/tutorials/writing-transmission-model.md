# Writing a transmission model

Most models stay within `BranchingProcess` and change the offspring distribution (a function, [`ClusterMixed`](@ref) or multi-type). For a transmission process that is different in kind, such as density dependence, a contact structure or a continuous-time model on a fixed population, subtype [`TransmissionModel`](@ref) and reuse the rest of the package: interventions, natural history, line lists and fitting. This page assumes [Extending EpiBranch](extending.md).

A model describes transmission alone. The natural history (`progression`), interventions, population characteristics and observation are added by the user with a [`ModelSpec`](@ref), and a model gets them without storing or defining anything: `simulate(ModelSpec(MyModel(...); progression = [...], interventions = [...], attributes = attr))` applies each one. Two complete examples come first, then a table of the methods a model can define.

## Offspring-driven: a minimal model

A model whose cases each make a number of contacts defines one method, `generate_offspring`. With `single_type_offspring` as well, the closed-form likelihood of chain sizes works:

```@example writing_model
using EpiBranch
using Distributions
using StableRNGs

struct MyModel{O, G} <: TransmissionModel
    offspring::O
    generation_time::G
end

# How many people this case could infect. The package creates them, gives
# each an infection time, and applies interventions and natural history.
EpiBranch.generate_offspring(model::MyModel, parent, state) =
    rand(state.rng, model.offspring)

# Optional: lets the analytical functions and likelihoods use the offspring distribution.
EpiBranch.single_type_offspring(m::MyModel) = m.offspring

my_model = MyModel(NegBin(0.8, 0.5), Exponential(5.0))
loglikelihood(ChainSizes([1, 2, 3, 1, 5]), my_model)
```

The log-likelihood comes from the closed-form chain-size distribution of the negative binomial (R = 0.8, k = 0.5), with no simulation.

## Structure-driven: patients on a hospital bay

A model whose contacts a count cannot describe defines the contacts themselves. Here patients lie in beds arranged in a ring around a bay. An infectious patient can infect only the patients in the two neighbouring beds, each with probability `p`. The bay has a fixed number of patients, and a patient can be exposed by both neighbours.

```@example writing_model
using Random: AbstractRNG

struct HospitalBay <: TransmissionModel
    beds::Int
    p::Float64      # probability that an exposure of a neighbour infects
end

# Patients run out because each is infected at most once, so no
# population-wide susceptible fraction is applied on top.
EpiBranch.population_size(::HospitalBay) = EpiBranch.NoPopulation()

# Create every patient at the start and infect the first `n_initial`.
function EpiBranch.initialise_state(m::HospitalBay, sim_opts::EpiBranch.SimOpts,
        interventions, transitions, attributes, rng::AbstractRNG)
    state = EpiBranch.new_state(m, transitions, attributes, rng)
    EpiBranch.add_individuals!(state, m.beds, interventions)
    EpiBranch.seed!(state, 1:(sim_opts.n_initial), interventions, transitions)
    return state
end

# The neighbours in the beds either side, each with a potential infection time
# drawn from a generation time with mean 5 days.
function EpiBranch.contacts_of(m::HospitalBay, patient, state::EpiBranch.SimulationState)
    i = patient.id
    neighbours = (i == 1 ? m.beds : i - 1, i == m.beds ? 1 : i + 1)
    result = Tuple{eltype(individuals(state)), Float64}[]
    for bed in neighbours
        neighbour = individuals(state)[bed]
        EpiBranch.is_infected(neighbour) && continue
        push!(result, (neighbour, patient.infection_time + rand(state.rng, Gamma(2.0, 2.5))))
    end
    return result
end

# The per-exposure probability, as a risk alongside the interventions.
struct BedTransmission
    p::Float64
end
EpiBranch.transmission_risks(m::HospitalBay) = (BedTransmission(m.p),)
EpiBranch.competing_risk(r::BedTransmission, parent, contact, state) =
    Risk(block_probability = 1.0 - r.p)
```

Simulate 200 outbreaks on a bay of 30 patients, each started by one infected patient, first without interventions and then with isolation one day after symptom onset on average:

```@example writing_model
bay = HospitalBay(30, 0.6)
stop = [Extinction(), MaxGenerations(50)]
n_infected(s) = count(is_infected, individuals(s))

no_control = simulate(ModelSpec(bay), 200; n_initial = 1, stopping_rules = stop,
    rng = StableRNG(11))

iso = Isolation(delay = Exponential(1.0), duration = 14.0)
isolating = ModelSpec(bay; interventions = [iso],
    attributes = clinical_presentation(incubation_period = LogNormal(1.0, 0.4)))
with_isolation = simulate(isolating, 200; n_initial = 1, stopping_rules = stop,
    rng = StableRNG(11))

(no_control = mean(n_infected.(no_control)),
 with_isolation = mean(n_infected.(with_isolation)))
```

Isolation, natural history and the line list work on the new model without further code. Isolation reduces the mean number of patients infected per outbreak.

## What a model defines

Each row is one capability. Define only the rows that the model needs; the first two give simulation, the rest are optional.

| Capability | Define | Needed when |
|---|---|---|
| Simulation, one case at a time | [`generate_offspring`](@ref)`(model, parent, state)` | The model is offspring-driven: each case makes a number of contacts |
| Simulation, from listed contacts | [`contacts_of`](@ref)`(model, node, state)` and [`EpiBranch.initialise_state`](@ref) | The model is structure-driven: a network, or a fixed population that infections use up |
| A probability of transmission for each pair | [`EpiBranch.transmission_risks`](@ref)`(model)` and a [`competing_risk`](@ref EpiBranch.competing_risk) method for each risk | The model has its own per-pair probability, such as a coupling between patches |
| A simulation loop of your own | [`EpiBranch.simulate_once`](@ref), [`EpiBranch.sellke_race!`](@ref) and `EpiBranch.supplies_contacts` | The model is a continuous-time race, as the household and network models are |
| Defaults for a fixed population | subtype [`EpiBranch.FixedPopulationProcess`](@ref) | The model has a window of infectiousness for each host and takes `initial_cases` |
| Tracing through people not yet infected | `EpiBranch.reads_settled_state(::MyModel) = false` | A ring of tracing should grow through a contact before it settles as a case |
| Closed-form results | [`single_type_offspring`](@ref)`(model)` | Analytical functions should work for the model |
| A closed form for some models only | [`EpiBranch.has_single_type_law`](@ref) | A cheaper test than calling `single_type_offspring` exists |
| Likelihood of data not through the offspring law | `loglikelihood` methods | Data other than chain sizes are fitted |
| Likelihood of infection times | an [`InfectionLayer`](@ref) subtype and [`EpiBranch.contact_structure`](@ref) | The model is simulated in continuous time and fitted to infection times |
| Population size and number of types | `population_size` or [`EpiBranch.population`](@ref), and `n_types` | The model has them; the defaults are `NoPopulation()` and `1` |
| A generation time under another name | [`EpiBranch.model_generation_time`](@ref)`(m)` | The distribution is not in a field called `generation_time` |
| Natural history, interventions, attributes, observation | nothing | The user adds them with a `ModelSpec` |

The sections below give the detail for each group of rows. The helpers that structures use to seed cases, read an introduction hazard or build a layer are listed in the [API reference](../api.md#Writing-a-transmission-model).

### Offspring-driven simulation

[`generate_offspring`](@ref)`(model, parent, state)` returns the number of contacts the case `parent` makes (a single number, or one per type for a multi-type model). The simulation calls it once per case, when the case's infection is decided, creates that many contacts, gives each an infection time from the `generation_time` of your model, and works out which are infected, in order of infection time.

Return the number of contacts the case could infect if no control measures existed, without looking at whether the case is isolated or vaccinated. Interventions act afterwards, when the simulation decides which contacts are infected; that is the only place they affect transmission. The simulation also runs `initialise_individual!` on the new contacts and the hooks of the interventions on the contacts of each case, the clinical transitions and `resolve_individual!` on each new case, and keeps the running totals (`cumulative_cases`, `current_generation`, `extinct`, `max_infection_time`).

Because the count may read the case's state, a ring of contact tracing reaches a case's contacts only once the case's own infection is decided, unless the model declares [`EpiBranch.reads_settled_state`](@ref)`(::YourModel) = false`. Then a ring that reaches a person not yet infected draws their contacts at once and grows through them, as it does on a [`BranchingProcess`](@ref) with a `Distribution` of offspring.

### Structure-driven simulation

A structure-driven model has contacts a count cannot describe: a contact network, or a household or metapopulation model in which a susceptible can be exposed by several infectious people at once and infections use up a fixed population. It defines [`contacts_of`](@ref)`(model, node, state)` and [`EpiBranch.initialise_state`](@ref).

- `contacts_of` returns the people the case `node` exposes, as `(contact, infection_time)` pairs. The simulation asks once per case, when the case's infection is decided. Return existing people (on a network), or create new ones with [`EpiBranch.make_contact!`](@ref). Do not set `:infected` yourself. A person exposed by several cases is infected at most once, by the earliest exposure that gets through; one that is blocked is not tried again.
- `initialise_state` sets up the fixed population with [`EpiBranch.new_state`](@ref), [`EpiBranch.add_individuals!`](@ref) and [`EpiBranch.seed!`](@ref).
- A ring of contact tracing grows past a person only once they settle as a case, unless the model declares `reads_settled_state(::YourModel) = false`. Then `contacts_of` is also asked about a traced person not yet settled, as though they were infected at time 0, and the ring grows through whoever it names. If the person settles as a case, those are the people they expose, each at the time given plus their infection time.

`contacts_of` follows the same rule as `generate_offspring`: return every potential contact and let the interventions decide infection. If the model has its own probability of transmission per pair, do not filter on it in `contacts_of`. Return the contact and let the probability decide infection through [`EpiBranch.transmission_risks`](@ref)`(model)`, which returns a tuple of risks, each with a `competing_risk` method. The contact is then still created and passed to the hooks of the interventions for its infector, where contact tracing and ring vaccination reach it. The probability is weighed together with susceptibility, infectiousness and interventions. The bay above does this with `BedTransmission`.

### A simulation loop of your own

A model can run its own simulation loop, as the continuous-time household and network models do, with a race of its own. Such a model receives the other model parts as arguments. Define [`EpiBranch.simulate_once`](@ref)`(m::MyModel, sim_opts; interventions, attributes, progression, observation, recorder, rng)`, read the parts from the arguments, and work out anything you need there from `progression`, such as the start of the infectious period with [`EpiBranch.infectious_from`](@ref)`(progression)`. `simulate` calls it once, or again until the outcome matches a `condition`; the method itself takes no `condition`. A model with its own `simulate_once` also calls `EpiBranch.apply_observation!(observation, state, rng)` itself at the end of the run, as [`MixingProcess`](@ref) does.

Run the continuous-time simulation with [`EpiBranch.sellke_race!`](@ref), passing it `sim_opts`: it applies the `max_time` limit, settles each case as it is infected (its clinical transitions and the interventions' `resolve_individual!`), and updates the running totals for you. For contact tracing and ring or group vaccination to act, the model also declares `EpiBranch.supplies_contacts(::MyModel) = true` and passes `sellke_race!` a `contacts` function naming each case's contacts. Without them those interventions have no effect. `simulate` warns once per run, naming each such intervention and noting that its own effect on a case still applies. [Routes for your own model](routes.md) covers a model that has several routes.

A model over a fixed population, with a window of infectiousness per host, subtypes [`EpiBranch.FixedPopulationProcess`](@ref), which supplies the defaults the built-in structures share:

- The `max_cases` and `max_generations` keyword defaults are left off ([`EpiBranch.honours_termination_controls`](@ref)).
- [`EpiBranch.validate_process_windows`](@ref) warns when the window's `until` states miss a terminal state of the progression. It reads the window from a field `window` holding an [`EpiBranch.InfectiousWindow`](@ref). A process that stores the window elsewhere defines a method of [`EpiBranch.process_window`](@ref) instead. [`EpiBranch.resolved_from`](@ref) turns an unset `from` into the state implied by the progression.
- The model takes `initial_cases`: [`EpiBranch.supports_initial_cases`](@ref) is `true` for it, and [`EpiBranch.validate_initial_cases`](@ref) checks the IDs against [`EpiBranch.host_count`](@ref), which reads `population_size` unless it is not a number, when the structure defines it. Its race seeds the chosen hosts with [`EpiBranch.seed_initial_cases!`](@ref).

A loop that does not use the race instead calls [`resolve_transitions!`](@ref EpiBranch.resolve_transitions!)`(state, individual)` once per case, after its population characteristics and intervention values are set, and then each intervention's [`resolve_individual!`](@ref EpiBranch.resolve_individual!)`(intervention, individual, state)`. The first runs the clinical transitions and records the timeline values (`:onset_time`, `:outcome_time`, ...) that the line list, the likelihoods and interventions such as `Isolation` read.

### Closed-form results and likelihoods

For the analytical functions that work from the offspring distribution (`reproduction_number`, `extinction_probability`, `epidemic_probability`, `probability_contain`, `proportion_transmission`, `chain_size_distribution`), define [`single_type_offspring`](@ref)`(model)`, returning the offspring distribution (or anything with a `chain_size_distribution` method). The analytical functions then work for your model.

If a model only sometimes has a closed-form law (a multi-type or multi-window model, say, or a single-type offspring with no closed-form `chain_size_distribution` method), the default [`EpiBranch.has_single_type_law`](@ref) already handles this: it calls `single_type_offspring` and reports `false` when that throws or when the result has no `chain_size_distribution` method, so `chain_size_distribution` and `loglikelihood(ChainSizes, model)` fall back to simulation. Specialise it only if there is a cheaper way to know, without calling `single_type_offspring`, that no law is available.

For likelihoods of data that do not go through the offspring distribution, define methods of `loglikelihood` directly.

To evaluate the likelihood of a simulated outbreak with the pairwise survival likelihood, the model subtypes [`InfectionLayer`](@ref) and builds it from the simulated state with [`EpiBranch.infection_layer_columns`](@ref) and [`EpiBranch.layer_host_times`](@ref), which gives the removal stretches of the interventions under [`EpiBranch.REMOVAL_STRETCHES_KEY`](@ref). Its `loglikelihood` for a `ModelSpec` calls [`EpiBranch.validate_infection_likelihood`](@ref) first, so an intervention that has not declared [`EpiBranch.infection_likelihood_compatible`](@ref) is refused rather than evaluated without its effect.

### Other values

If your model has values for them, also define `population_size` (or [`population`](@ref EpiBranch.population), returning a [`Population`](@ref)) and `n_types`; the defaults (`NoPopulation()` and `1`) are fine otherwise. If your generation-time distribution is not stored in a field called `generation_time`, define [`model_generation_time`](@ref EpiBranch.model_generation_time)`(m)` to return it.

## Fitting a structure-driven model to infection times

A structure-driven model simulated in continuous time can use the pairwise survival likelihood, whose generative model is that continuous-time simulation. Beyond the infection times, it needs to know who could have infected whom. Define a type for the infection data that subtypes [`InfectionLayer`](@ref) and give it a [`contact_structure`](@ref EpiBranch.contact_structure) method returning either a vector of group memberships, for groups whose members all mix, or a list of each person's contacts. "Layer" here means the infection data for a contact structure. The fields below are the ones the likelihood reads; [`EpiBranch.infection_layer_fields`](@ref) builds all but `contacts` with one shared number type:

```@example writing_model
struct MyInfections{T <: Real} <: InfectionLayer
    contacts::Vector{Vector{Int}}    # contacts[i]: who host i can infect
    infection_time::Vector{T}        # NaN if never infected
    infectious_time::Vector{T}       # the infectious window opens
    removal_time::Vector{T}          # and closes (Inf if still open)
    is_index::Vector{Bool}           # introduced from outside
    community_end::T                 # community introductions stop
    followup_end::T                  # observation ends (Inf if absent)
    host_times::NamedTuple           # per-host times a live kernel reads (empty if absent)
    seeded::Vector{Bool}             # chosen as initial cases (optional; needs `seeded_hosts`)
end
EpiBranch.contact_structure(d::MyInfections) = d.contacts
EpiBranch.seeded_hosts(d::MyInfections) = d.seeded

function MyInfections(contacts, infection_time, infectious_time, removal_time, is_index;
        community_end = Inf, followup_end = Inf, host_times = (;), seeded = nothing)
    fields = EpiBranch.infection_layer_fields(length(contacts), infection_time,
        infectious_time, removal_time, is_index;
        community_end, followup_end, host_times, seeded)
    return MyInfections(contacts, fields...)
end

# Four hosts in a line. Host 1 was introduced; host 4 was never infected.
infections = MyInfections([[2], [1, 3], [2, 4], [3]],
    [0.0, 2.0, 5.0, NaN], [0.0, 2.0, 5.0, 0.0], [4.0, 6.0, 9.0, 9.0],
    [true, false, false, false]; community_end = 0.0)
pairwise_surv_loglik(Exponential(3.0), infections)
```

[`compile_contact_pairs`](@ref) and [`pairwise_surv_loglik`](@ref) work on it with no further methods, including the per-pair, covariate and community-hazard terms. For a model of your own, `loglikelihood` needs one method passing on to them (a sketch, with `contacts`, `kernel`, `hazard` and `community_end` as fields of the model; the last two are the rate and the `until` of its `IntroductionHazard`):

```julia
Distributions.loglikelihood(d::MyInfections, m::MyContactModel; susceptibility = nothing) =
    pairwise_surv_loglik(m.kernel, d; external_hazard = m.hazard, susceptibility)
```

Reading a simulated outbreak into the layer is one method of [`infections`](@ref), the function that the package models extend. With it and a `loglikelihood` method for the `ModelSpec`, [`score_function_gradient`](@ref) works on your model too (a sketch):

```julia
function EpiBranch.infections(state::SimulationState, model::ModelSpec{<:MyContactModel};
                              followup_end = Inf, host_times = ())
    columns = EpiBranch.infection_layer_columns(state, model)
    process = model.process
    return MyInfections{Float64}(process.contacts, columns..., process.community_end,
        followup_end, EpiBranch.layer_host_times(state, model, host_times),
        EpiBranch.seeded_column(state))
end

function Distributions.loglikelihood(d::MyInfections, model::ModelSpec{<:MyContactModel})
    EpiBranch.validate_infection_likelihood(model)
    return loglikelihood(d, model.process; susceptibility = model.interventions)
end
```

Passing the interventions as `susceptibility` lets the likelihood account for vaccination. A community hazard needs a finite `community_end`, or the likelihood of anyone never infected is zero. The package already defines a method that reads a bare process as a model with no interventions.

`HouseholdInfections` and `NetworkInfections` are the layers in the package itself. The lower-level `PairwiseSurvivalData` holds the rows of the likelihood but not the possible infectors or their infection times. A kernel given as a function still receives a row index there. Use an `InfectionLayer` with a [`PairKernel`](@ref) instead, or supply the information yourself through a function of the row index.

`pairwise_surv_loglik` and `pairwise_surv_loglik_by_component` sum the same terms in different groupings: the first gives one total, the second one per connected component. A different grouping (by stratum, by spatial patch) is an [`EpiBranch.PairwiseReduction`](@ref) subtype with `EpiBranch.ngroups` and `EpiBranch.group` methods, run with [`EpiBranch.pairwise_reduce`](@ref)`(reduction, kernel, data, layout)`. Here the two groups sum to the total above:

```@example writing_model
struct ByStratum <: EpiBranch.PairwiseReduction
    stratum::Vector{Int}
    nstrata::Int
end
EpiBranch.ngroups(r::ByStratum) = r.nstrata
EpiBranch.group(r::ByStratum, host) = r.stratum[host]

layout = compile_contact_pairs(infections)
EpiBranch.pairwise_reduce(ByStratum([1, 1, 2, 2], 2), Exponential(3.0), infections, layout)
```

A sampler that moves one person's infection time at a time evaluates only the terms that change. [`pairwise_affected_hosts`](@ref)`(layout, j)` lists them: `j` and the susceptibles `j` could infect. [`pairwise_surv_loglik_hosts`](@ref)`(kernel, data, layout, hosts)` sums their share of the likelihood from the same layout. The change is the sum after the move minus the sum before, at a cost set by `j`'s contacts. [`pairwise_surv_loglik_change`](@ref)`(kernel, data, layout, j, time)` does both evaluations around a move of `j`'s infection time. A [`MassActionHazard`](@ref) is refused because every term then depends on every window.

## Next steps

- [Routes for your own model](routes.md): several routes of transmission, each with its own window.
- [Observation models](observation-models.md): a new way cases are observed.
- [Extension reference](extending-reference.md): reserved per-person values and the continuous-time models.
