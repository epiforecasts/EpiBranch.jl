# Design

This page explains, in epidemiological terms, how EpiBranch represents an
outbreak: how each case's potential infections, their timing and the control
measures that stop them are generated, and why simulating an outbreak and
fitting a model to data use the same model. How to write new pieces in Julia is
in [Extending EpiBranch](@ref); the principles and rules for changing the
package itself are in [Notes for contributors](contributing.md).

## Core idea

A contact causes infection unless something stops it first, and the earliest
blocker wins.

Each case first gets a number of potential secondary cases from the offspring
distribution, with mean R and dispersion k, and with no reference to time or
control measures. Each potential infection is then given a time, from the
generation-time distribution. Finally, anything that could prevent it is
considered: the infector being isolated before that time, the contact having
been vaccinated, the contact being less susceptible or the infector less
infectious. The infection happens only if none of these blocks it.

Because these steps are separate, the offspring distribution can be analysed
on its own, and extinction probabilities and chain-size distributions can be
written down exactly where the distribution allows, with no simulation. Control
measures become removals before a given time, as in survival analysis: treating
the blockers as competing risks on the hazard of transmission is the same
mechanism as Kenah's pairwise survival analysis and dynamic survival analysis.

## Three steps for every potential transmission

When [`simulate`](@ref) runs a model person by person, every potential
transmission goes through the same three steps. Only the first depends on the
transmission model; the other two work the same way for every model. A model
that qualifies can instead be run as daily counts. That run has no individual
transmissions to pass through the steps (see [Simulating daily counts](@ref)).

As an illustration, an index case gets three potential secondary cases, at days
3, 6 and 9 after infection. It is isolated on day 5. The first infection goes
ahead, the other two are blocked by isolation, and the case has one secondary
case.

### 1. Who could be infected (depends on the model)

For a branching process this is a draw from the offspring distribution: a
single count, or a count per type for a multi-type model. The mean (R) and
dispersion (k) come from that distribution, as in `NegBin(2.5, 0.16)` for
R = 2.5 and k = 0.16. If a contact matrix is supplied, it sets the mixing
between types.

This is the only step a transmission model defines, and it does so in one of
two ways. A branching process and its variants (**offspring-driven** models)
draw a number of potential secondary cases for each case. Models of a fixed
population (**structure-driven** models) cannot, because a susceptible can be
exposed by several infectious people at once and infections use up the
population. The network, household, homogeneous and mixing models simulate such
a population in continuous time, working out when each person is infected from
the contacts between pairs. A structure-driven model can also list the people
each case exposes and when, and a person exposed by several cases is infected
at most once, by the earliest exposure that gets through; the hospital bay in
[New transmission structures](tutorials/new-structures.md) is an example.
Either way the model only says who is in contact with whom.

### 2. When (the same for every model)

Each potential infection is given a transmission time from the infector's
infectiousness profile, the generation-time distribution. That distribution can
be the same for everyone or built for each case, so the timing can depend on
anything known about the case: its incubation period, or any other value
recorded about it. This is the *potential* time of transmission, from the
hazard h(t) in survival-analysis terms (see [Connection to survival
analysis](@ref)).

### 3. Whether anything stops it (the same for every model)

Each potential infection is decided on its own, infected or not, by checking
everything that could block it. A contact is infected only if nothing blocks
it: the earliest removal before the transmission time wins. Possible blockers
are:

- the infector being less infectious (a value below 1);
- the contact being less susceptible (a value below 1);
- the infector having been isolated, or otherwise removed, before the
  transmission time;
- any intervention, such as vaccination of the contact;
- a probability of transmission that belongs to the pair rather than to either
  person, such as the transmission probability of a network contact.

On a branching process, susceptibility and infectiousness are checked in the
same way as interventions, with no special treatment, and so is the end of an
infectious period. The continuous-time models apply susceptibility and
infectiousness as multipliers on the rate of transmission instead, and end the
infectious period by closing it.

Contacts who were exposed but not infected are kept in the output, because
contact tracing and vaccination reach them too. This is also how the number of
contacts traced, vaccines given or tests used is counted.

### Consequences of the separation

Because the offspring distribution does not depend on time or control
measures, it can be analysed with standard tools: the epidemic threshold from
the dominant eigenvalue, extinction probability from the probability
generating function, chain-size distributions, closed-form likelihoods.
These can also be used with gradient-based fitting. Interventions act on the
timing and on whether a transmission is blocked, never on the offspring
distribution: isolation removes the later part of the infectious period,
contact tracing moves that removal earlier, and vaccination lowers
susceptibility. The cumulative generation-time distribution evaluated at an
intervention time is the probability that a transmission happens before the
intervention, and one minus it is the survival function. The same quantities
therefore appear in simulation and in Kenah's pairwise likelihood, and the
effectiveness of an intervention can be estimated from observed generation
times using the quantities used to simulate.

### Simulating daily counts

For a branching process in which nothing about a person feeds back on transmission, `simulate` can run the cohort of people infected on each day instead of each person. The cohort infects a Poisson number of people on each later day, with a mean given by the total infectiousness of the cohort, the reproduction number on that day and the generation time. The cost grows with the number of days rather than the number of cases, with the exceptions below. `simulate` returns a [`CountSimulationState`](@ref) that builds the people, and so the line list, only when they are asked for.

The three steps above do not apply to this engine. It uses the cohort's total infectiousness, the generation time on whole time steps, and, for a finite population, depletion of the susceptibles and the doses of any vaccination campaign. A model qualifies only when its interventions and attributes leave this unchanged; otherwise, and for any run the counts cannot answer, `simulate` runs the individual path. A transmission model opts in through `EpiBranch.count_rule` ([A model that runs on counts](@ref)). The conditions are in [Simulating daily counts without individuals](tutorials/count-simulation.md).

The cost depends on the offspring law:

- A negative binomial cohort needs one gamma draw for its total infectiousness, so the cost does not depend on the number of cases.
- A Poisson lognormal or Poisson Weibull cohort needs one draw for each member, and the state keeps these draws to share out the infections of the cohort when the people are built. Time and memory grow with the number of cases as well as the number of days.
- Any other discrete offspring law (a model with one window) keeps an offspring count for each member. The generation time sets the day on which each offspring falls. Time and memory again grow with the number of cases.
- A finite population does not change the cost: each day's contacts are allocated among the people of each type, and infections are shared among the cohorts in proportion to the contacts each made.
- A `max_generations` other than `nothing` tracks each day's cohort by generation, at a cost that grows with its value.

## The five parts of a model

A model is the whole description of how the data arise. It has five parts:

- **transmission**: how infection spreads between people, and nothing else;
- **disease**: the natural history within each case, the timed states it moves
  through (latent, infectious, onset, severe, recovered or died), with
  treatment as a step it may pass through;
- **population characteristics**: who the people are (age, susceptibility,
  infectiousness), which can affect transmission, the course of disease, and
  whom interventions reach;
- **interventions**: what is done about it (isolation, tracing, vaccination);
- **observation**: how cases are seen. Per-case reporting (the probability that a case is reported and the delay to its report) is a `Reporting` step of the disease progression, so each case records whether and when it was reported. Observation models cover the chain-level recording, such as `MinimumSize` and `ChainDetection`, which turn the true outbreak into the chains that are observed. A case definition classifies each case as confirmed, probable or suspected from the events recorded on it in the same way. An intervention can read the classification of a case at any time during the run. The line list shows it after the run.

These match how epidemiologists describe an outbreak: a pathogen spreads,
infection causes disease, in a population of people, under a response, watched
through surveillance. Keeping the five separate, instead of folding the disease
or the policy into the transmission model, means each can be replaced on its
own, and the same disease, interventions or observation can be used with any
transmission model.

The parts depend on each other. Population characteristics affect
transmission, disease and who interventions reach; the infectious period is
defined by the disease states. These links are worked out when a model is
simulated or evaluated, and each part is specified only once. A network or
household model, for example, opens the infectious period at a state the
disease part records, and a branching process checks at the start of a
simulation that the progression produces the state a window opens at.

### Attributes of a person

Each simulated person has their place in the transmission tree, their
infection time, their susceptibility and their infectiousness, plus a
free-form set of further values (age, isolation time, vaccination status, and
so on) that population characteristics, interventions and clinical transitions
read and write. The values the package uses are listed in [Individual state and
reserved keys](@ref).

### Modes of intervention

An intervention acts in one of these ways:

- it lowers a person's **susceptibility**, the probability of infection given
  exposure (vaccination, prior immunity);
- it lowers a case's **infectiousness**, its onward transmission (treatment);
- it **removes** a case from transmission from a given time (isolation,
  quarantine), cutting short the infectious period;
- it **ends an infection** before symptom onset (`abort_infection!`, as in
  post-exposure vaccination), after which the case transmits nothing, has no
  onset and makes no further clinical transitions;
- it **prevents symptoms** in a vaccinated person whose infection goes ahead
  (`disease_efficacy = (symptomatic = ...,)`);
- it **changes severity** through the clinical transitions, for example a
  vaccine that lowers the chance of severe disease.

A contact is infected only if it passes the infector's infectiousness, its own
susceptibility, and the timing against any removal or ended infection. This is
step 3 above.

An intervention can also act on people other than the one it is called for. It
proposes `InterventionAction` values (a person, a time and an effect), such as
tracing a contact or vaccinating a ring, and the engine admits them through one
protocol on every transmission model, so that capacity limits and scheduling
apply to them in the same way as to the effects on the case itself. The protocol
is described in [Writing an intervention](tutorials/writing-interventions.md)
and [Extending EpiBranch](@ref).

Interventions are applied in the order they are listed. A policy that starts on
a given date, or stops after a number of cases, is described by wrapping the
intervention in [`Scheduled`](@ref) instead of giving every intervention its
own start date. `Scheduled` judges each action at its own date, not at the
infection time of the case. With isolation starting on day 14, a case infected on
day 8 whose isolation falls on day 15 is isolated, and an isolation dated
before day 14 is undone. The hook contract and a worked example are in [Writing
an intervention](tutorials/writing-interventions.md).

### Multi-type branching processes

Several types (age groups, risk groups, spatial patches) are supported in the
draw of secondary cases, as in a stratified model. For an infector of type `j`,
the numbers of secondary cases of each type are drawn together, with the mixing
between types from a contact matrix and the form of the distribution from the
offspring distribution. Each contact is given a type. Interventions and output
are unchanged, because they act on individual people, not on types.

## Host timeline and transmission-route windows

!!! note "Planned"
    The continuous-time half of this is built: `RouteWindow` records a route's
    opening state, the states that end it, its contact-interval distribution
    and whom it reaches, and the continuous-time simulation handles several
    routes per case, each ended separately, for any model that supplies them.
    Branching processes also simulate several windows per case (see
    [Infectiousness windows](@ref)). What is designed but not yet built is the
    mixture distribution of secondary cases and its closed forms, so exact
    results are not yet available for models with several routes.

Some diseases spread by several routes, each open over a different part of a
case's illness. Ebola spreads in the community while a case is ill, in
hospital between admission and discharge, and at funerals between death and
burial. Isolation cuts the community route short but not the others.

The simplest model has one offspring distribution and one generation-time
distribution. The general version treats a case's natural history as a
**host timeline**, a sequence of timed states from infection (infectious,
onset, severe, died or recovered, buried), and transmission as a set of
**route windows** on that timeline. A route window (`RouteWindow`) has a state
at which infectiousness begins, the states that end it, a contact-interval
distribution for the timing within it, whom it reaches, the state from which
contacts are listed for tracing, and the proportion of contacts that can be
traced. It has no offspring distribution. A branching process draws the number
of secondary cases for each route from a separate type, `Infectiousness`, which
pairs an offspring distribution with the window it is drawn for. Because the
timeline is the disease part of the model, the window names the state at which
it opens, and the progression must produce that state. A window that opens at a
state the progression never produces does not open, and the model warns about
it.

This brings several mechanisms under one. A funeral route runs between death
and burial, a hospital route between admission and discharge, and isolation
lowering R is a route cut short by removal. The community route is the
simplest window (from infection, never cut short), which gives the plain
branching process. The latent period becomes the transition from infection to
infectiousness, the generation time is the latent period plus the
contact-interval draw, and isolation is one removal state among death, recovery
and burial.

All of this happens in steps 2 and 3; step 1 stays the same, and can still be
analysed on its own. R remains the reproduction number a case would have if
never removed, and the realised R follows from the removals: shortening the
infectious period blocks more contacts and lowers it. k remains the dispersion
of the number of secondary cases, deliberately not tied to the length of the
infectious period. The number of secondary cases is never drawn from a
duration, and step 1 stays independent of timing.

A window contributes contacts only once its opening state has happened, so a
survivor never has funeral contacts and no contact is created only to be
removed. The distribution of secondary cases that drives outbreak size is then
a mixture: community contacts for everyone, plus funeral contacts for the
proportion who die. Once built, it will have a closed form when each part is a
negative binomial and fall back to simulation otherwise, so exact results and
simulation will still agree.

The same quantities let a household or metapopulation model reuse this at a
smaller scale: a household is one route window limited to its members, with
the contact-interval distribution as the window's timing and the infectious
period as its end.

## What goes in core and what in an extension

EpiBranch is one package. A transmission structure goes in core, under `src/`, when it needs only what the package already depends on: `HomogeneousProcess` and `MixingProcess` take their contacts from mass action over a population or its groups, `NetworkProcess` and `RoutedNetwork` from an adjacency list, and `HouseholdProcess` from a list of household sizes. A contact structure that needs only plain Julia data goes in core, whichever model type it is.

A feature that needs a package the core does not depend on goes in a package extension under `ext/`, loaded when that package is. Reading a Graphs.jl graph as the contact network of a `NetworkProcess` is one, and so are the plotting, file-reading and automatic-differentiation integrations. The extension holds only the code that touches the other package. What it extends stays defined in core.

A structure that does not belong in EpiBranch at all can be written outside it, using only the public names. `test/testutils/outside_structure.jl` is a small structure that does this, and a test checks with ExplicitImports that it reaches EpiBranch only through public names, so the seams stay reachable. [New transmission structures](tutorials/new-structures.md) shows how to write one.

## One model for simulating and fitting

`simulate` (generate outbreaks) and `loglikelihood`
(evaluate the likelihood of data under a model) read the same model, with all five parts.
Simulating forward and fitting to data therefore use the same assumptions.

The infection likelihood conditions on who received an intervention, and does
not include the probability of that receipt. It therefore refuses a model part
that has not declared itself compatible, as set out in [Likelihood
compatibility](@ref) in the extension reference. If isolation reduced
transmission in the outbreak that produced the data, the likelihood of the
observed chain sizes is only correct because the same model applies isolation
too. To compare scenarios, build one model per scenario, each the same
transmission model under a different response; a counterfactual is a new model
with the part you want changed.

### Fitting to counts

Counts of new cases per day or week have no exact likelihood under a branching process. A signal ([`Signal`](@ref)) reads a population quantity off a simulated outbreak over a time interval, such as the new cases of a transition or the number currently in a state. A [`SignalSeries`](@ref) pairs a signal with a measurement density and an observed series, and a [`SignalData`](@ref) groups several series observed over one outbreak. `loglikelihood(data, model)` simulates the model once and adds the log-density of each observation given the value its signal read off that single path. The result is a one-sample Monte Carlo estimate, for use with gradient-free samplers and particle methods (see [Choosing a sampler](@ref)). A count-level run is evaluated on the people built from its counts. The [Inference](tutorials/inference.md) tutorial gives an example.

### Exact results and simulation

Where a closed form exists, EpiBranch uses it; simulation covers the rest, and
the two give the same answers. Most interventions change outbreaks in ways
that depend on timing and have no closed form. Isolation is an exception: a
case isolated at time T keeps a secondary case with a probability that is a
mixture over T (the generation time's cumulative distribution, adjusted for
leaky or finite isolation), and the mixture over cases is computed
numerically. The exact results are refused for a model that includes an
intervention with no closed form, and the answer comes from simulating it. An
intervention whose effect on the offspring distribution is exact, in this
sense or a simpler one, can say so and is then included.

New simulation behaviour comes from new interventions and transmission models.
On the closed-form side, two kinds of addition fit in:

- **Offspring specifications** replace what a branching process draws for each
  case, for example letting the offspring parameters vary from chain to chain.
  They are used in simulation for the draw of secondary cases and in closed-form
  results through their chain-size distribution.
- **Observation models** describe how the true outbreak becomes data. An
  observation model turns the distribution of true chain sizes into a
  distribution of observed ones, so it uses the same likelihood as the true
  sizes and needs no likelihood of its own. In simulation it marks the observed
  cases on a finished run.

Some combinations have closed forms. Poisson offspring with a
gamma-distributed rate gives the `gborel` chain-size distribution from
epichains, and the closed form is chosen automatically for that combination.
When the offspring parameters vary between chains in another way, the
chain-size distribution is integrated numerically over that variation; other
offspring distributions without a closed form use simulation.

### Choosing a sampler

Closed-form likelihoods are deterministic functions of the parameters. They
work with automatic differentiation, which computes their gradients, and therefore
with gradient-based samplers such as the No-U-Turn Sampler (NUTS), a form of
Hamiltonian Monte Carlo. Simulation-based likelihoods use random numbers, and
each evaluation is a noisy estimate, and the gradient of a single simulation is
not a useful estimate of the gradient of the expected likelihood.
Gradient-based samplers should therefore not be used with them; use
gradient-free samplers (Metropolis–Hastings, particle methods) instead, as the
[Inference](tutorials/inference.md) tutorial shows.

## Connection to survival analysis

The generation-time distribution g(t) = h(t)/R is the normalised
infectiousness profile, and its cumulative distribution G(t) is the cumulative
hazard divided by R. When isolation happens at time t_iso, the probability that
a given transmission falls before isolation is G(t_iso) and after it is
1 − G(t_iso): transmission is right-censored at isolation. The generation-time
distribution is linked to the epidemic growth rate r by the Euler–Lotka
equation R = 1/M_g(−r), where M_g is its moment generating function. The same
two quantities, the generation-time distribution and the censoring time, appear
both in simulation and in Kenah's pairwise likelihood. Inference within this
framework therefore fits the same quantities it simulates from.

## References

- Kenah E, Lipsitch M, Robins JM (2008). Generation interval contraction and epidemic data analysis. *Mathematical Biosciences* 213(1):71–79. [doi:10.1016/j.mbs.2008.02.007](https://doi.org/10.1016/j.mbs.2008.02.007)
- Kenah E (2011). Contact intervals, survival analysis of epidemic data, and estimation of R0. *Biostatistics* 12(3):548–566. [doi:10.1093/biostatistics/kxq068](https://doi.org/10.1093/biostatistics/kxq068)
- KhudaBukhsh WR, Choi B, Kenah E, Rempala GA (2020). Survival dynamical systems: individual-level survival analysis from population-level epidemic models. *Interface Focus* 10(1):20190048. [doi:10.1098/rsfs.2019.0048](https://doi.org/10.1098/rsfs.2019.0048)
- Wallinga J, Lipsitch M (2007). How generation intervals shape the relationship between growth rates and reproductive numbers. *Proceedings of the Royal Society B* 274(1609):599–604. [doi:10.1098/rspb.2006.3754](https://doi.org/10.1098/rspb.2006.3754)
