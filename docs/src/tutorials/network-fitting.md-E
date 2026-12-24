# Fitting network data

A `NetworkProcess` model can be fitted to data as well as simulated.

```@example network_fitting
using EpiBranch
using Distributions
using StableRNGs
using Graphs
nothing # hide
```

**Data you need:**

- the contact network;
- who was infected and when;
- for each case, when their infectious period started and when it ended, by
  recovery or isolation, and any stretch of isolation or quarantine they were
  released from before it ended;
- which cases started the outbreak (the index cases), unless you fit a
  community hazard.

You do not need to know who infected whom.

**What you can estimate:** the parameters of the contact-interval
distribution, such as its mean, which sets the rate of infecting contacts
along each link, and, if you include one, the rate of community introductions.

The method is the pairwise survival likelihood of [Kenah
(2011)](https://doi.org/10.1093/biostatistics/kxq068), which the [household
models](household-fitting.md) also use. Each person is at risk from each of their
contacts for as long as that contact is infectious. For each case, the
likelihood counts the combined risk from all their contacts who were
infectious at the time they were infected. The simulation and the likelihood
describe the same model. Fitting a simulated outbreak should recover the
values it was simulated with.

[`network_infections`](@ref) extracts these data from a simulated outbreak,
and [`pairwise_surv_loglik`](@ref) evaluates the log-likelihood of a given
contact-interval distribution. If the interventions in the model isolate or
quarantine a case, the data record when that happened, and their contacts
are not at risk from them during it. A case isolated for good counts as infectious only
up to isolation.

!!! note "Partial protection is in the data"
    Isolation that still lets some transmission through is recorded in the
    data as a stretch of reduced hazard rather than a gap, and both
    `pairwise_surv_loglik` and `loglikelihood(data, model)` evaluate it. A
    efficacy of a vaccine against infection is allowed for by
    `loglikelihood(data, model)` with the vaccination in `model`. A fitted
    leaky `leaky_efficacy` `e` is a hazard ratio: it multiplies the hazard per
    contact by `1 - e`. A person whose risk of infection would be `1 - S`
    then has risk `1 - S^(1 - e)`, or `1 - r S^(1 - e) - (1 - r) S` when the vaccine
    protects only a share `r` (`all_or_nothing_efficacy = r`). A published efficacy
    against the attack rate is a different quantity.

!!! warning "Removals must not depend on who infected whom"
    The likelihood takes each person's removal time and vaccination dates as
    fixed data and does not model how they came about, so it is a partial
    likelihood conditional on them. That is valid when removals and doses
    depend only on the observed history (onsets, detections, infections of
    neighbours) and on parameters other than the contact interval.
    Onset-triggered isolation and forward tracing along the network meet this.
    A removal that depends on the unobserved transmission tree, such as
    [`SourceTracing`](@ref), does not; `loglikelihood(data, model)` refuses it. When building an [`InfectionLayer`](@ref) from real data, check that
    the removal mechanism does not depend on who infected whom.

There is no one-call fitting function. Here we evaluate the log-likelihood at
a grid of mean contact intervals and take the best one, the maximum likelihood
estimate, for an outbreak simulated with a mean of 6 days on a small-world
network of 2000 people:

```@example network_fitting
g_fit = watts_strogatz(2000, 6, 0.1; rng = StableRNG(5))
truth = ModelSpec(NetworkProcess(g_fit, Exponential(6.0));
    progression = [
        Transition(:infectious; from = :infection, delay = LogNormal(0.5, 0.3)),
        Transition(:recovered; from = :infectious, delay = 5.0, terminal = true)])
data = network_infections(simulate(truth; n_initial = 5, rng = StableRNG(6)), truth)

# log-likelihood of an exponential contact interval with mean `scale` days
ll(scale) = pairwise_surv_loglik(Exponential(scale), data)
grid = 3.0:0.25:9.0
grid[argmax(ll.(grid))]                # ll.(grid) evaluates ll at every grid value
```

The estimate is close to the 6 days the outbreak was simulated with.
`loglikelihood(data, truth)` gives the log-likelihood at the contact-interval
distribution of the model.

The contact-interval distribution can be the same for every link, depend on
who is in contact with whom (a function of the infector's and the susceptible
person's numbers, `(infector, susceptible) -> Distribution`, for example to
let it depend on age), or be set link by link (a list laid out like the
contact list). [Covariates and time-varying transmission](@ref) covers
distributions that also depend on the calendar or on events during the
outbreak. [Fitting household data](household-fitting.md) shows how to fit with
Bayesian inference in Turing.

A network within households, in which not everyone in a household is in
contact with everyone else, is fitted the same way: give the actual
within-household contacts as the network. On a directed network, the people
who can infect person `i` are those who list `i` as a contact.

## Fitting several routes

A `RoutedNetwork` model, such as the household-and-community one in
[Several routes at once](@ref), is fitted the same way. The population below is
the one built there. [`routed_network_infections`](@ref) reads one infectious
window per route from a simulated outbreak, and `pairwise_surv_loglik(windows,
data)` evaluates the log-likelihood of a given set of route kernels: survival
sums the hazard of every route. The event term of an infected person sums the
hazard from every route and every possible infector before taking its log. The
estimate for the household route is therefore not biased by ignoring the
contribution of the community route, or the other way round.

```@example network_fitting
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

routes() = [
    RouteWindow(:household; until = (:recovered,),
        kernel = Weibull(1.5, 4.0), reach = hh_adj),
    RouteWindow(:community; until = (:recovered,),
        kernel = Exponential(30.0), reach = comm_adj)]
nothing # hide
```

```@example network_fitting
truth2 = ModelSpec(RoutedNetwork(routes());
    progression = [Transition(:recovered; from = :infection, delay = 10.0,
        terminal = true)])
data2 = routed_network_infections(
    simulate(truth2; n_initial = 3, rng = StableRNG(7)), truth2)

# log-likelihood at a candidate community mean, holding the household route
# at the kernel it was simulated with
ll2(community_scale) = pairwise_surv_loglik(
    [
        RouteWindow(:household; until = (:recovered,),
            kernel = Weibull(1.5, 4.0), reach = hh_adj),
        RouteWindow(:community; until = (:recovered,),
            kernel = Exponential(community_scale), reach = comm_adj),
    ],
    data2
)
grid2 = 15.0:2.5:45.0
grid2[argmax(ll2.(grid2))]
```

close to the 30-day mean `routes` simulated the community route with.

`truth2` above has no interventions, so neither route loses exposure to
isolation here. Had it been simulated with a lapsing isolation instead, one
with a finite `duration` such as `Isolation(delay = Exponential(2.0), duration = 7.0)`
rather than a permanent one, `pairwise_surv_loglik` would take it out of the
exposure of each route the way the simulation applies it: every route loses
exposure during the stretch a case is isolated for, and has it back once
released. An isolation wrapped in `OnRoutes` is not read this way.

!!! warning "Data that stop before the outbreak ends (right-censoring)"
    If your data stop at a date, pass that date as `followup_end` to
    `network_infections` (or to `NetworkInfections` when you build the data
    yourself). Infections and exposure after that date are then ignored, and
    cases still infectious at that date are treated as not yet recovered.
    Without it, the likelihood assumes that follow-up continued until the
    outbreak was over.

    `progression_loglik` takes the same date as `followup_end` and treats a
    step that has not happened by then as censored, which is the right
    likelihood when every infected case is in the data. If cases enter the data
    because a later event, such as a report, happened by that date, pass
    `truncated = true` to condition the observed delays on that; see the
    `progression_loglik` docstring.

!!! note "Community introductions and index cases"
    With an `IntroductionHazard`, pass its rate to `pairwise_surv_loglik`
    (`pairwise_surv_loglik(kernel, data; external_hazard = 0.02)`). The
    community then has to explain the cases with no infectious contact, up to
    `community_end` in the data. Without one, those index cases are taken as given. A
    model with some community transmission and a model with none cannot be
    compared by letting the rate of the hazard shrink towards zero: fit the two
    separately. [Fitting a community hazard](@ref) explains why.

!!! warning "What cannot be fitted yet"
    - A route kernel that is a [`PairKernel`](@ref) is not yet represented in
      the routed likelihood; `loglikelihood(data, model)` stops with an
      error for such a model. Leaky isolation on a `RoutedNetwork` is not
      represented either: the routed likelihood evaluates it as
      if the case were not isolated, without reporting an error.
    - In real data infection times are not observed. They have to be estimated
      together with the parameters, from symptom onsets and the disease
      timeline (data augmentation), as described in [Fitting household data with unobserved infection
      times](household-fitting-unobserved.md). This page has no worked example of that
      for networks.
    - If the log-likelihood is `-Inf`, the data contain a case the model
      cannot explain, such as someone infected when none of their contacts was
      infectious and there is no community hazard.
    - To fit a `Gamma` contact interval or community hazard with Turing, use
      `NUTS(; adtype = AutoMooncake())`, with the Mooncake package installed
      and loaded (`using Mooncake`); the default sampler settings fail for
      `Gamma`. `Exponential` and `Weibull` work with the defaults.
