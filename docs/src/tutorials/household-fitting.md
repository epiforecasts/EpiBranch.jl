# Fitting household data

If you know who was infected in each household and when, you can estimate the
contact-interval distribution, which sets how fast infection spreads within
households.

**Data you need:**

- the household each person belongs to;
- who was infected and when;
- for each case, when their infectious period started and ended;
- which case in each household was the index case, through whom the household
  was found.

You do not need to know who infected whom.

**What you can estimate:** the parameters of the contact-interval
distribution, such as its mean, and, if you include one, the rate of community
introductions.

```@example household_fitting
using EpiBranch
using Distributions
using StableRNGs
nothing # hide
```

## The pairwise likelihood

The method is the pairwise survival likelihood of Kenah (2011). Each person is
at risk from each infectious housemate for as long as that housemate is
infectious. For each case, the likelihood counts the combined risk from all
housemates who were infectious at the time they were infected. The simulation
is the same model as the likelihood, and fitting a simulated outbreak should
recover the values it was simulated with.

[`household_infections`](@ref) extracts these data from a simulated outbreak,
and [`pairwise_surv_loglik`](@ref) evaluates the log-likelihood of a given
contact-interval distribution. Here we evaluate it at a grid of mean contact
intervals and take the best one, the maximum likelihood estimate, for an
outbreak in 500 households of four simulated with a mean contact interval of 4
days:

```@example household_fitting
truth = ModelSpec(HouseholdProcess(fill(4, 500), Exponential(4.0));
    progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)])
data = household_infections(simulate(truth; rng = StableRNG(3)), truth)

# log-likelihood of an exponential contact interval with mean `scale` days
ll(scale) = pairwise_surv_loglik(Exponential(scale), data)
grid = 2.0:0.5:6.0
grid[argmax([ll(s) for s in grid])]
```

The estimate is close to the 4 days the outbreak was simulated with.

!!! note "Partial protection changes what is estimated"
    Suppose the model that produced the data had partial protection in place
    throughout, such as a vaccine's efficacy or differences in
    susceptibility or infectiousness. Each blocks a fraction
    `p` of contacts and lowers the rate of infecting contacts by the factor
    `1 - p`. Fitting then estimates that lower rate instead of the rate the
    model was given. Fitting with `loglikelihood(data, model)`, where `model`
    includes the vaccination, allows for a vaccine's efficacy against
    infection. A fitted leaky `leaky_efficacy` `e` is a hazard ratio: it
    multiplies the hazard per contact by `1 - e`. A person whose risk of
    infection would be `1 - S` then has risk `1 - S^(1 - e)`, or
    `1 - r S^(1 - e) - (1 - r) S` when the vaccine protects only a share `r`
    (`all_or_nothing_efficacy = r`). The fall in the
    household secondary attack rate is smaller than `e`. A published
    efficacy against the attack rate is a different quantity. Isolation or quarantine that stops all transmission is
    recorded in the data, and the likelihood allows for it. Isolation that
    still lets some transmission through is recorded too, as a stretch of
    reduced rather than zero hazard, which both `pairwise_surv_loglik` and
    `loglikelihood(data, model)` evaluate it.

!!! warning "Removals must not depend on who infected whom"
    The likelihood takes each person's removal time and vaccination dates as
    fixed data and does not model how they came about, so it is a partial
    likelihood conditional on them. That is valid when removals and doses
    depend only on the observed history (onsets, detections, infections of
    household members) and on parameters other than the contact interval.
    Onset-triggered isolation and household forward tracing meet this. A
    removal that depends on the unobserved transmission tree, such as
    [`SourceTracing`](@ref), does not; `loglikelihood(data, model)` refuses it. When building an [`InfectionLayer`](@ref) from real data, check that
    the removal mechanism does not depend on who infected whom.

The contact-interval distribution can also depend on who infects whom, for
example adults transmitting faster than children, through a function
`(infector, susceptible) -> Distribution` of the two people's numbers, as in
[Households that differ in composition](@ref). The same
function works for simulating and for fitting, and fitting a simulated
outbreak recovers each of its parameters.
[Covariates and time-varying transmission](@ref) covers contact intervals
that also depend on the infector's infection date, on the calendar, or on
events recorded during the outbreak.

## Fitting with Turing

For Bayesian inference, add the log-likelihood to a model in
[Turing](https://turinglang.org/). The example below puts a prior on the log
of the contact rate (1 over the mean contact interval) and samples it with
NUTS, a Hamiltonian Monte Carlo sampler. [`compile_household_pairs`](@ref)
prepares the household structure once, outside the model, so that each
evaluation is faster; the result is the same.

```@example household_fitting
using Turing

layout = compile_household_pairs(data)   # household structure, prepared once

@model function household_fit(data, layout)
    log_rate ~ Normal(-1, 1)             # prior: log of the within-household contact rate
    mean_interval = 1 / exp(log_rate)    # mean contact interval in days
    Turing.@addlogprob! pairwise_surv_loglik(Exponential(mean_interval), data, layout)
end

chain = sample(StableRNG(4), household_fit(data, layout), NUTS(), 300; progress = false)

# posterior median and 95% credible interval of the mean contact interval
mean_interval = exp.(-vec(chain[:log_rate]))
quantile(mean_interval, [0.025, 0.5, 0.975])
```

The posterior median is close to the true 4 days. 300 draws from one chain
keep this example fast; for a real analysis, run several chains for longer and
check convergence (for example the R-hat values in `summarize(chain)`).

## Real data

!!! warning "Infection times are not observed"
    In real data you do not see infection times. They have to be estimated
    together with the parameters, from symptom onsets and test results and the
    delays in the disease timeline (data augmentation), with
    `pairwise_surv_loglik` giving the likelihood of each set of infection
    times. Unless you use `EarliestInfected()` (below), prepare the layout
    once with `compile_household_pairs`, outside the model, and reuse it: it
    stays valid as long as the households and the set of people ever
    infected stay the same. [An example is in Fitting household data with unobserved infection times](household-fitting-unobserved.md).

!!! warning "Data that stop before the outbreak ends (right-censoring)"
    If your data stop at a date, outbreaks in some households may still be
    going. Pass that date as `followup_end` to `household_infections` (or to
    `HouseholdInfections` when you build the data yourself). Infections and
    exposure after that date are then ignored, and cases still infectious at
    that date are treated as not yet recovered. The hazard's `until` is the day
    community introductions stop.

    `progression_loglik` takes the same date as `followup_end` and treats a
    step that has not happened by then as censored, which is the right
    likelihood when every infected case is in the data. If cases enter the data
    because a later event, such as a report, happened by that date, pass
    `truncated = true` to condition the observed delays on that; see the
    `progression_loglik` docstring.

!!! warning "Index-case ascertainment"
    Households are usually found through their first detected case, the
    recruited index case. Without a community hazard, the likelihood takes
    each household's index case as given: they need no infector. But the first
    detected case need not be the first infected. When infection times are
    estimated, a housemate can be given an earlier infection time than the
    index case. That housemate then has nobody who could have infected
    them, and those infection times are impossible.

    Use `compile_household_pairs(data; condition_on = EarliestInfected())` to
    take as given whichever member has the earliest infection time. That
    person can change from one set of estimated infection times to the next,
    so call it inside the model at every evaluation instead of reusing one
    layout, which is slower. Passing `condition_on = EarliestInfected()` to
    `loglikelihood(data, model)` does the same without building the layout
    yourself.

    Neither rule covers every way recruitment can depart from the model. Both take exactly one member per household as given. Co-primary cases, infected from outside at about the same time, are assumed to come from household transmission unless the model has a community hazard. Households may also enter the study because the index case was detected, had symptoms or had secondary cases. Such households are unrepresentative and bias the estimates unless the likelihood is conditioned on that recruitment.

If the log-likelihood is `-Inf`, the data contain a case the model cannot
explain, such as someone infected when none of their housemates was infectious
and there is no community hazard.

## Fitting a community hazard

The `rate` of an `IntroductionHazard` is the rate, per person per day, of infection from the
community (outside the household). It can be fitted too, with one caution: a
model with some community transmission and a model with none cannot be
compared by letting the rate shrink towards zero. Fit the two
separately and compare them.

The two models treat index cases differently. With a rate of 0,
index cases are taken as given and add nothing to the likelihood. With any
positive rate, written α, the model has to explain the index
cases as community introductions: an index case infected at time `t` adds
`log(α) - α t` to the log-likelihood. As α shrinks towards zero, introductions
become so rare that the observed ones are explained ever worse, and the
log-likelihood falls towards `-Inf`. The log-likelihood therefore jumps at α =
0, and a likelihood ratio between "some community transmission" and "none"
cannot be read off near zero.

!!! details "The log-likelihood near zero"
    Away from that one point, the log-likelihood behaves regularly. Dropping
    the terms that do not involve α, near zero it is `n_ext log(α) - α T`,
    where `n_ext` is the number of cases only the community can explain and
    `T` is the total time the population is exposed to the community. On the
    log(α) scale this is a straight line of slope `n_ext`. The slope stays
    close to `n_ext` while α is small and falls to zero at the maximum
    likelihood estimate.

## A community hazard that differs between people

In a cluster-randomised or case-triggered study, the community hazard is
where an intervention's indirect effect shows, so each arm needs its own.
The `rate` of an `IntroductionHazard` takes a vector with one rate or distribution per person,
or a function `j -> rate or distribution` of person `j`'s number, and the
simulation and the likelihood both read it. A person given a rate of zero is
never infected from outside. Here the second half of the households has its
community hazard multiplied by a rate ratio, which is fitted along with the
baseline rate and the contact interval:

```julia
n = 1000
in_arm = [h > n ÷ 2 for h in 1:n for _ in 1:4]
hazard(θ) = exp(θ[2]) .* ifelse.(in_arm, exp(θ[3]), 1.0)

model = ModelSpec(
    HouseholdProcess(fill(4, n), Exponential(3.0);
        introductions = IntroductionHazard(rate = hazard([log(3.0), log(0.02), log(0.5)]), until = 30.0));
    progression = [Transition(:recovered; from = :infection, delay = 5.0, terminal = true)]
)
data = household_infections(simulate(model; rng = StableRNG(1)), model)
layout = compile_household_pairs(data; external_hazard = 0.1)
loglik(θ) = pairwise_surv_loglik(
    Exponential(exp(θ[1])), data, layout; external_hazard = hazard(θ)
)
```

The same `θ[3]` can also scale the vaccinated people's susceptibility in the
contact interval, so that one rate ratio acts on infection from inside and
outside the household alike.

!!! note "Gamma distributions with Turing"
    To fit a `Gamma` contact interval or community hazard with Turing, use
    `NUTS(; adtype = AutoMooncake())`, after adding the Mooncake package to
    your environment and loading it with `using Mooncake`. The default sampler
    settings fail for
    `Gamma` with a `MethodError` that comes from a dependency of this package.
    `Exponential` and `Weibull`, the distributions used above, work with the
    defaults.

## Final statuses only, with no infection times

Some household studies, such as a serosurvey after an outbreak, record
final infection statuses without infection times.
[`HouseholdFinalStatuses`](@ref) gives the likelihood of that kind of data under the
same community hazard and within-household kernel, from the final-size
recursion of [Ball (1986)](https://doi.org/10.2307/1427301), with no
infection times at all; `missing` marks anyone not followed up.

```@example household_fitting
final_truth = HouseholdProcess(fill(4, 300), Exponential(4.0);
    introductions = IntroductionHazard(rate = 0.05, until = 30.0))
final_state = simulate(
    ModelSpec(final_truth;
        progression = [Transition(:recovered; from = :infection, delay = 6.0,
            terminal = true)]);
    rng = StableRNG(11))
statuses = [is_infected(ind) for ind in individuals(final_state)]

# log-likelihood of an exponential contact interval with mean `scale` days
ll(scale) = loglikelihood(
    HouseholdFinalStatuses(statuses),
    HouseholdProcess(fill(4, 300), Exponential(scale);
        introductions = IntroductionHazard(rate = 0.05, until = 30.0));
    window = 6.0
)
grid = 2.0:0.5:6.0
grid[argmax([ll(s) for s in grid])]
```

The estimate from final statuses alone is close to the 4 days used in the
simulation.
