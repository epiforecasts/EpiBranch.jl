# Network models

`NetworkProcess` simulates an outbreak on a fixed contact network, in which
each person can infect only the people they are in contact with. This page
also shows what isolation and contact tracing achieve on that structure.

The model works as follows:

- The population is a fixed set of people, and a contact network says who is
  in contact with whom. Each person is a *node* of the network, and each link
  (an *edge*) joins two people who can infect each other.
- Each person can be infected once.
- An infected person is infectious for a period set by the disease timeline.
  For each of their contacts, the time until they would make an infecting
  contact is drawn from a **contact-interval distribution** (passed as the
  `kernel` argument): the time from the start of the infector's infectious
  period to a contact with that person that would transmit if nothing
  intervened.
- Transmission happens only if that contact falls inside the infector's
  infectious period. If the infector has recovered by then, or is in
  isolation at the time, the
  contact does not infect.

The contact interval is a waiting time for one pair of people. It is not the
generation time or the serial interval, which also depend on the latent and
infectious periods and on how many contacts a case has. An `Exponential(θ)`
contact interval (mean θ days) means a constant rate of infecting contacts of
1/θ per day along each link.

There is no reproduction number to set. In a [`BranchingProcess`](@ref) the
offspring distribution says how many people each case infects. Here the number
follows from how many contacts each person has, the contact-interval
distribution and the infectious period. Because transmission depends on how
long someone is infectious, ending the infectious period early prevents onward
transmission.

## Defining a network

`NetworkProcess` takes the contact network and the contact-interval
distribution. The network is a list with one entry per person, numbered from
1: entry `i` holds the numbers of the people person `i` is in contact with.
In the examples on this page every link shares the same contact-interval
distribution; it can also depend on who is in contact with whom (see
[Fitting network data](network-fitting.md)).

The disease timeline is a `progression` of [`Transition`](@ref)s, attached
with a [`ModelSpec`](@ref):

- an optional latent period, `Transition(:infectious; from = :infection, …)`;
- an infectious period, ending in recovery, marked `terminal = true`.

Contact intervals are timed from the start of the infectious period: from
becoming infectious if you give a latent period, otherwise from infection.

The code below builds a small population by hand: 20 households of four
people, in which everyone is in contact with everyone else in their household.
Each household is linked to the next by one contact between two of their
members, which closes the households into a ring. You can skip the details of
`household_ring`; it only produces the list of contacts.

```@example networks
using EpiBranch
using Distributions
using StableRNGs

function household_ring(n_households, household_size)
    n = n_households * household_size
    contacts = [Int[] for _ in 1:n]          # an empty contact list per person
    for h in 0:(n_households - 1)
        members = (h * household_size + 1):(h * household_size + household_size)
        for i in members, j in members
            if i != j                        # nobody is their own contact
                push!(contacts[i], j)        # add j to i's contacts
            end
        end
        # one contact between this household and the next
        a = h * household_size + 1
        b = (mod(h + 1, n_households)) * household_size + 1
        push!(contacts[a], b)
        push!(contacts[b], a)
    end
    return [sort(unique(c)) for c in contacts]
end

adjacency = household_ring(20, 4)
model = ModelSpec(NetworkProcess(adjacency, Exponential(3.0));
    progression = [
        Transition(:infectious; from = :infection, delay = LogNormal(1.6, 0.5)),
        Transition(:recovered; from = :infectious, delay = 7.0, terminal = true),
    ])
```

Here the latent period is `LogNormal(1.6, 0.5)`, whose parameters are the mean
and standard deviation of the *log* of the delay, giving a median of about 5
days. Each case is then infectious for 7 days. With a mean contact interval of
3 days, a case infects any one of its contacts with probability
1 - exp(-7/3), about 90%, if nothing intervenes. Most links transmit, but not
all.

A matrix works too: `NetworkProcess(A, kernel)` treats any nonzero `A[i, j]`
as a two-way contact between `i` and `j`, whatever `A[j, i]` holds. Values in
the matrix are ignored; the matrix only says who is in contact, and every
contact shares the same contact-interval distribution.

!!! note "One-way contacts"
    The network can be directed, for one-way contacts such as a carer visiting
    a patient. Then person `i`'s list holds the people `i` can infect, who
    need not be the people who can infect `i`. The matrix form always makes
    contacts two-way, so build one-way contacts as a list or as a directed
    Graphs.jl graph.

## Generating a network with Graphs.jl

A contact list built by hand suits small or bespoke structures.
[Graphs.jl](https://juliagraphs.org/Graphs.jl/), the standard Julia graph
library, has generators for larger ones. After `using Graphs`, you can pass a
graph straight to `NetworkProcess`: each vertex of the graph becomes a person and its neighbours
become their contacts. The list and matrix forms above need nothing extra.

```@example networks
using Graphs

# A small-world network of 400 people: mostly local contacts, so that the
# contacts of a person tend to be in contact with each other, with a few
# long-range links.
g = watts_strogatz(400, 6, 0.1; rng = StableRNG(1))

model_ws = ModelSpec(NetworkProcess(g, Exponential(3.0));
    progression = [Transition(:recovered; from = :infection, delay = 7.0, terminal = true)])
state = simulate(model_ws; n_initial = 1, rng = StableRNG(3))
println("Final size: ", state.cumulative_cases, " of ", nv(g))
```

With most links transmitting, a single index case reaches the whole network.

Any generator that returns a graph works, and the choice of graph is a
modelling assumption. A few that map onto common assumptions, for `n` people:

- `watts_strogatz(n, d, p)`: small-world. Each person starts linked to their
  `d` nearest neighbours on a ring, and each link is rewired at random with
  probability `p`, giving local clustering with a few long-range links.
- `barabasi_albert(n, d)`: scale-free. The number of contacts per person is
  heavy-tailed: a minority of highly connected people drive spread. This is
  roughly the network counterpart of an overdispersed offspring distribution
  (small k).
- `stochastic_block_model(...)`: groups that are densely connected inside and
  sparsely connected between them, a natural fit for households or
  communities.
- `euclidean_graph(n, dims; cutoff)`: people placed at random in space and
  linked when they are close. Clustering then comes from proximity, as in
  spatial outbreak models. It returns the graph and the distances together;
  take the graph with `g, _ = euclidean_graph(...)`.

The contact-interval distribution, the disease timeline and population
characteristics attach in the same way whatever the source of the graph.

## Interventions on a network

| Intervention | What it does on a network |
|:-- | :-- |
| Isolation of cases: [`Isolation`](@ref), or an `:isolated` transition | Stops the case transmitting while they are isolated. An `:isolated` transition, or `Isolation(duration = Inf)`, ends their infectious period; with a finite `duration` a case still infectious when released transmits again ([below](#Several-routes-at-once)). |
| Partial protection: leaky isolation, a vaccine's efficacy | Blocks a fraction of the infecting contacts. The pair keeps meeting, and blocking a fraction `p` of contacts lowers the rate of infecting contacts along that link by the factor `1 - p`. |
| Individual differences in susceptibility or infectiousness | Multiply the rate of infecting contacts along each of that person's links by the person's factor. |
| [`ContactTracing`](@ref) | Traces a case's contacts in the network and quarantines them ([below](#Contact-tracing-on-a-network)). |
| [`RingVaccination`](@ref), [`GroupVaccination`](@ref) | Supported, including delays to vaccination and capacity limits, with the limits in the box below. |
| [`MassVaccination`](@ref) | Supported: it doses the whole population before the race starts, needing no contacts. |

Protection that people already have before the outbreak, such as prior
immunity, can be given as a population characteristic, through a
contact-interval distribution that depends on who is in contact with whom (see
[Covariates and time-varying transmission](@ref)), or as an intervention of
your own (see [Extending EpiBranch](extending.md)).

!!! warning "Limits on interventions on a network"
    - Ring vaccination with an `eligibility_window` set vaccinates a contact
      not yet exposed as though the window were open, since their infection
      time is not yet known. Once the network settles the contact's
      infection, it withdraws the dose if the window turns out not to cover
      it, which frees any capacity the dose had used.
    - Forward tracing can reach the contacts who had not been infected by the
      time the case was. Contacts infected before the case, including the
      case's own infector, are reached only by [`SourceTracing`](@ref).
    - Whether a contact is protected when exposed depends on whether they had
      been traced or vaccinated by then. Once a contact has been given a ring
      vaccination date, tracing them again later does not change it. A case
      whose infection has already happened in the simulation is not changed by
      anything learned later.

## Simulating

[`simulate`](@ref) runs one outbreak and returns its full record, and
[`linelist`](@ref) turns that record into a table with one row per case.

```@example networks
rng = StableRNG(42)
state = simulate(model; n_initial = 1, rng = rng)

println("Final outbreak size: ", state.cumulative_cases, " of ", length(adjacency))
```

`state.cumulative_cases` is the total number of people infected. The
population is the network, so an outbreak cannot grow beyond the number of
people in it: susceptible people run out.

One run is one possible outbreak. To see the distribution of final sizes, run
the outbreak many times, each with a different random seed (here 200 runs,
seeds 1 to 200):

```@example networks
sizes = [simulate(model; n_initial = 1, rng = StableRNG(i)).cumulative_cases
         for i in 1:200]
println("Mean size: ", round(sum(sizes) / length(sizes), digits = 1))
```

The mean is below the population of 80 because some outbreaks stop before
leaving the first household or two.

## Age, risk group and other individual characteristics

Each person's characteristics, such as age or risk group, are drawn once at
the start and do not change during the outbreak. They appear as columns of the
line list.

```@example networks
attrs = [
    demographics(age_distribution = Uniform(0, 80)),
    clinical_presentation(incubation_period = LogNormal(1.6, 0.5)),
]

model_attrs = ModelSpec(NetworkProcess(adjacency, Exponential(3.0));
    progression = [Transition(:recovered; from = :infection, delay = 7.0, terminal = true)],
    attributes = attrs)
state = simulate(model_attrs; n_initial = 1, rng = StableRNG(7))

df = linelist(state)
println("Cases: ", size(df, 1),
    "; mean age: ", round(sum(df.age) / size(df, 1), digits = 1))
```

Transmission here does not depend on age, and the cases' mean age is close to
that of the whole population, 40 years.

## Isolation curtails onward spread

Transmission can happen only during the infectious period. A case who is
isolated soon after becoming infectious infects fewer of their contacts. The
simplest way to model this is to add an `:isolated` transition to the disease
timeline: every case isolates after a delay, and isolation ends their
infectious period. By default a network's infectious period ends at whichever
comes first of recovery, death and isolation. For isolation triggered by
symptom onset, with testing and only some cases detected, use the
[`Isolation`](@ref) intervention instead, as in the next section.

Here a fast contact interval (mean 1.5 days) spreads through the whole ring of
households when nothing stops it. Isolating each case after a delay with a
mean of 2 days from infection holds the outbreak back.

```@example networks
kernel = Exponential(1.5)

baseline = ModelSpec(NetworkProcess(adjacency, kernel);
    progression = [
        Transition(:recovered; from = :infection, delay = 10.0, terminal = true)])

isolating = ModelSpec(NetworkProcess(adjacency, kernel);
    progression = [
        Transition(:recovered; from = :infection, delay = 10.0, terminal = true),
        Transition(:isolated; from = :infection, delay = Exponential(2.0))])

base_sizes = [simulate(baseline; n_initial = 1, rng = StableRNG(i)).cumulative_cases
              for i in 1:200]
iso_sizes = [simulate(isolating; n_initial = 1, rng = StableRNG(i)).cumulative_cases
             for i in 1:200]

println("Mean size, no isolation:   ",
    round(sum(base_sizes) / length(base_sizes), digits = 1))
println("Mean size, with isolation: ",
    round(sum(iso_sizes) / length(iso_sizes), digits = 1))
```

Without isolation every outbreak infects the whole population. With isolation,
most outbreaks stay within a few households.

## Contact tracing on a network

In a branching process a case's contacts are new people, created as they are
needed. On a network the contacts are fixed people, and different cases share
contacts. The same person can be named by several cases, and in a clustered
network tracing often finds people who have already been found.

[`ContactTracing`](@ref) works on a network as it does elsewhere. A traced
contact is quarantined when they are traced, for the `duration` given to
the `Quarantine` action. If they are infected, or become infected later, they
do not transmit while in quarantine.

In the example below, cases develop symptoms after an incubation period with a
median of about 3 days (`LogNormal(1.0, 0.3)`) and isolate after a further
delay with a mean of 2 days. Isolation lasts 7 days (`duration = 7.0`), and every
case is still isolated when their 7-day infectious period ends. With probability `p`, each of an isolated case's
contacts is traced and quarantined, after a delay with a mean of 1 day from
the case's isolation, and stays in quarantine for good
(`Quarantine(duration = Inf)`). The network is a small world of 400 people with 6
contacts each. With a mean contact interval of 16 days and a 7-day infectious
period, each contact is infected with probability 1 - exp(-7/16), about a
third. Each case then infects around two people if nothing intervenes.

```@example networks
clinical = clinical_presentation(incubation_period = LogNormal(1.0, 0.3),
    prob_asymptomatic = 0.0)
iso = Isolation(delay = Exponential(2.0), test_sensitivity = 1.0,
    duration = 7.0)

ws = watts_strogatz(400, 6, 0.1; rng = StableRNG(1))

# The same model with different sets of interventions
build(interventions) = ModelSpec(NetworkProcess(ws, Exponential(16.0));
    progression = [Transition(:recovered; from = :infection, delay = 7.0,
        terminal = true)],
    interventions = interventions, attributes = clinical)

# Mean final size over 100 simulated outbreaks
function mean_final_size(interventions)
    sizes = [simulate(build(interventions); n_initial = 1,
                 rng = StableRNG(s)).cumulative_cases for s in 1:100]
    return round(sum(sizes) / length(sizes), digits = 1)
end

no_interventions = AbstractIntervention[]   # an empty list of interventions

println("no control:               ", mean_final_size(no_interventions))
println("isolation:                ", mean_final_size([iso]))
for p in (0.5, 1.0)
    ct = ContactTracing(probability = p, delay = Exponential(1.0),
        action = Quarantine(duration = Inf))
    println("isolation + $(round(Int, 100 * p))% tracing:  ", mean_final_size([iso, ct]))
end
```

Isolation alone cuts the mean outbreak size sharply. Tracing reduces it
further, by more when a larger share of contacts is traced.

## Several routes at once

In the models above every link works the same way: one contact-interval
distribution and one infectious period. Anything that ends the infectious
period therefore stops all transmission at once. That does not fit the most
common control measure: someone who self-isolates stops mixing in the
community but goes on infecting the people they live with.

`RoutedNetwork` gives different kinds of contact, here household and
community, each their own contact network, contact-interval distribution and
rule for when transmission along them stops. Each kind of contact is a
*route*, given as a [`RouteWindow`](@ref). Self-isolation can then stop
community transmission while household transmission continues.

The `until` argument of each route names the states that end it; the trailing
comma is needed to make a list of one item. Isolation and quarantine also stop
transmission on every route while the case is isolated or quarantined, and
with `duration = Inf` they end it for good; with a finite `duration`, a case
who is still infectious when released transmits again. To leave a route such as
a household open, wrap the intervention in [`OnRoutes`](@ref) naming the routes
it cuts: `OnRoutes(iso, (:community,))` is self-isolation at home.

The population below has 150 households of four, in which everyone is in
contact with everyone else, plus a sparser random network of community
contacts over the same 600 people, about six per person. Again you can skip
the details of the function that builds them.

```@example networks
function households_and_community(n_households, household_size, rng)
    n = n_households * household_size
    household = [Int[] for _ in 1:n]
    for h in 0:(n_households - 1)
        members = (h * household_size + 1):(h * household_size + household_size)
        for i in members, j in members
            if i != j
                push!(household[i], j)
            end
        end
    end
    community = [Int[] for _ in 1:n]
    for _ in 1:(3 * n)                   # 3n random links, about 6 per person
        a = rand(rng, 1:n)
        b = rand(rng, 1:n)
        if a != b && !(b in community[a])
            push!(community[a], b)
            push!(community[b], a)
        end
    end
    return household, community
end

hh_adj, comm_adj = households_and_community(150, 4, StableRNG(99))

clinical2 = clinical_presentation(incubation_period = LogNormal(0.5, 0.3),
    prob_asymptomatic = 0.0)
iso2 = Isolation(delay = Exponential(1.0), test_sensitivity = 1.0,
    duration = Inf)

# The scenarios differ only in whether isolation stops household
# transmission. Isolation always stops community transmission.
routes() = [
    RouteWindow(:household; until = (:recovered,),
        kernel = Weibull(1.5, 4.0), reach = hh_adj),
    RouteWindow(:community; until = (:recovered,),
        kernel = Exponential(30.0), reach = comm_adj)]
iso2_at_home = OnRoutes(iso2, (:community,))

# Mean final size over 80 simulated outbreaks, each started by 3 index cases
function mean_size(route_list, interventions)
    m = ModelSpec(RoutedNetwork(route_list);
        progression = [Transition(:recovered; from = :infection, delay = 10.0,
            terminal = true)],
        interventions = interventions, attributes = clinical2)
    sizes = [simulate(m; n_initial = 3, rng = StableRNG(s)).cumulative_cases
             for s in 1:80]
    return round(sum(sizes) / length(sizes), digits = 1)
end

println("no control:                                 ",
    mean_size(routes(), AbstractIntervention[]))
println("isolation away from home (all routes stop): ",
    mean_size(routes(), [iso2]))
println("self-isolation at home:                     ",
    mean_size(routes(), [iso2_at_home]))
```

The household contact interval is `Weibull(1.5, 4.0)` (shape 1.5 and scale 4
days, a mean of about 3.6 days). The community contact interval has a mean of
30 days, which makes each community link much less likely to transmit than a
household one. Isolation lasts for the rest of the infectious period
(`duration = Inf`).

Self-isolation at home prevents fewer cases than isolation away from home,
because household transmission continues. A model with a single infectious
period can only represent isolation away from home. Using one to stand for
self-isolation overstates what self-isolation achieves.

The basic reproduction number, what a case would achieve if never isolated, is
the same in all three scenarios. Isolation changes the number of people each
case actually infects, by an amount that depends on which routes it stops.

### Traceable contacts

Routes also differ in which contacts a case can name to contact tracers. A
case can name everyone in their household, but most community contacts are
strangers. `traceable` on a route is the probability that a case can name a
contact made on it (default 1). Contact tracing then reaches a named contact
with its own `probability`, so the chance that a community contact is traced
is `traceable × probability`. Someone who is both a household and a community
contact is named with the higher of the two `traceable` probabilities, since a
case can name the people they live with whether or not they also meet them
elsewhere.

```@example networks
# Slower isolation and more community contact than above, so that tracing has
# transmission left to prevent.
iso3 = Isolation(delay = Exponential(4.0), test_sensitivity = 1.0,
    duration = Inf)
ct3 = ContactTracing(probability = 0.9, delay = Exponential(0.5),
    action = Quarantine(duration = Inf))
traced_routes(community_traceable) = [
    RouteWindow(:household; until = (:recovered,),
        kernel = Weibull(1.5, 4.0), reach = hh_adj),
    RouteWindow(:community; until = (:recovered,),
        kernel = Exponential(15.0), reach = comm_adj,
        traceable = community_traceable)]

println("isolation only:                               ",
    mean_size(traced_routes(1.0), [iso3]))
traced = [mean_size(traced_routes(p), [iso3, ct3]) for p in (0.0, 0.5, 1.0)]
for (p, size) in zip((0.0, 0.5, 1.0), traced)
    println("isolation + tracing, community traceable $p: ", size)
end
issorted(traced; rev = true) && last(traced) < first(traced) / 2 ||  # hide
    error("the paragraph below reads these numbers as falling with " *  # hide
        "traceability, and they no longer do: $traced")  # hide
nothing  # hide
```

Tracing household contacts alone already helps. The more community contacts a
case can name, the more tracing prevents. Treating every route as fully
traceable overstates what tracing achieves whenever much of the transmission
happens between people who cannot name each other.

## Community introductions

Without introductions from outside, the outbreak starts from the index cases
and spreads only along the network. `introductions = IntroductionHazard(rate = 0.02, until = 30.0)`
adds a constant force of infection from outside the network: the rate, per
susceptible person per day, of being infected from the community, here a chance
of about 2% per day. `until` is the day after which no more introductions
happen; spread along the network continues after it. `IntroducedCases` brings
in cases at given times or at a rate instead, each infecting a person chosen at
random, in numbers that do not depend on how many susceptibles remain.

```@example networks
model_ext = ModelSpec(NetworkProcess(adjacency, Exponential(3.0);
        introductions = IntroductionHazard(rate = 0.02, until = 60.0));
    progression = [Transition(:recovered; from = :infection, delay = 7.0, terminal = true)])
state = simulate(model_ext; rng = StableRNG(11))
df = linelist(state)

println("Cases: ", size(df, 1),
    "; community introductions: ", count(df.index))
```

The line list's `index` column is `true` for cases with no infector in the
network: here, the community introductions. The other cases were infected
along the network, by someone in their own household or a neighbouring one.

## Continuing with given infections

To follow a recorded course, [`continue_with_infections!`](@ref) continues a paused run with a given number of people infected in each group over the step, in place of the infections the simulation would draw. A group is a function of the person at risk. The people infected are drawn from the hazards of the contacts still pending at the pause, each with its own time, in order of time. A person infected early in the step can therefore infect later in it. It returns, for each group, the summed hazard of its contacts over the step, the level of transmission the count implies (the count divided by that hazard) and the number of people at risk when the step starts. A count above the number of people reachable in its group throws an error at once. Every group with a contact at risk in the step has an entry, including a group with a count of 0 or left out of the counts, whose level is 0.

To continue with the infections themselves, pass a vector of named tuples `(id, time, infector)` instead of the counts. They are applied in order of time, with the interventions due in between. The levels and hazards are returned in the same way, under a single group `:all` unless `group` is given. An infection that is impossible in the state throws an error and leaves the state unchanged. Examples are an infection by an infector who is not yet infectious and an infection of a protected person.

```julia
state = simulate(model; n_initial = 3, max_time = 4.0)
(; level, hazard) = continue_with_infections!(model, state, Dict(:young => 5, :old => 2);
    max_time = 5.0, group = person -> person.id <= 50 ? :young : :old)
simulate(model, state; max_time = 10.0)    # carries on from day 5
```

An intervention can be used if it ends a person's infectious period (isolation) or blocks contacts for good and declares it with `EpiBranch.standing_block`. An intervention that proposes actions, such as [`ContactTracing`](@ref) or [`RingVaccination`](@ref), is also supported: its actions are applied up to each drawn infection and the rest at `max_time`. Any other blocking intervention is refused with an error. The same call works on the state of a [`HomogeneousProcess`](@ref) or a [`MixingProcess`](@ref), where every pair of people is in contact at the rate the model gives it. There, a model with an intervention that reads contacts, such as contact tracing or ring vaccination, is refused with an error.

## Fitting to data

To estimate the contact-interval distribution, and the rate of community introductions, from who was infected and when, see [Fitting network data](network-fitting.md). [Choosing an inference method](inference-overview.md) compares the options.
