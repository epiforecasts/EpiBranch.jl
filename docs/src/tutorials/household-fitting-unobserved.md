# Fitting household data with unobserved infection times

In real data infection times are not observed, and the pairwise likelihood of [Fitting household data](household-fitting.md) needs them. They are estimated together with the parameters, from symptom onsets and the delays in the disease timeline (data augmentation). This page does that with a slice sampler in Turing, and with a Metropolis-within-Gibbs loop written by hand.

```@example household_unobserved
using EpiBranch
using Distributions
using StableRNGs
using Turing
nothing # hide
```

Simulate a household outbreak with a known incubation period, and keep only what a household study would record: who lives with whom, each case's symptom onset, and which case in each household was recruited first. Infection times, which `pairwise_surv_loglik` needs, are not among them. The outbreak below is in 30 households of four, with a mean contact interval of 6 days and a 6-day infectious period:

```@example household_unobserved
truth = ModelSpec(HouseholdProcess(fill(4, 30), Exponential(6.0));
    progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)],
    attributes = clinical_presentation(incubation_period = LogNormal(1.5, 0.5)))
full = household_infections(
    simulate(truth; rng = StableRNG(5)), truth; host_times = (:onset_time,)
)

household_of = full.household_of
onset = full.host_times.onset_time
is_index = full.is_index
infected = findall(x -> !ismissing(x) && !isnan(x), onset)
nothing # hide
```

A candidate incubation delay for each case turns their onset into a candidate infection time, `onset[i] - delay[i]`, from which [`HouseholdInfections`](@ref) is rebuilt on every evaluation. `infectious_time` is the same as `infection_time` here, because `HouseholdProcess` starts the infectious period at infection. `removal_time` follows from the known, fixed recovery delay:

```@example household_unobserved
function augmented_infections(household_of, onset, is_index, infected, delay)
    T = eltype(delay)
    infection_time = fill(T(NaN), length(household_of))
    infection_time[infected] .= onset[infected] .- delay
    removal_time = infection_time .+ 6.0
    return HouseholdInfections(
        household_of, infection_time, infection_time, removal_time, is_index
    )
end
nothing # hide
```

The model below puts the same prior on the contact rate as before, and the known incubation distribution on each case's delay. Because a housemate's candidate infection time can come before the recruited index case's, [`compile_household_pairs`](@ref) is rebuilt with [`EarliestInfected()`](@ref) at every evaluation, as the index-case warning in [Fitting household data](household-fitting.md) says:

```@example household_unobserved
@model function household_fit_augmented(household_of, onset, is_index, infected)
    log_rate ~ Normal(-1, 1)
    mean_interval = 1 / exp(log_rate)
    delay ~ filldist(LogNormal(1.5, 0.5), length(infected))
    data = augmented_infections(household_of, onset, is_index, infected, delay)
    layout = compile_household_pairs(data; condition_on = EarliestInfected())
    Turing.@addlogprob! pairwise_surv_loglik(Exponential(mean_interval), data, layout)
end
nothing # hide
```

The likelihood is zero unless each case's infection time falls while one of their housemates is infectious. NUTS steers by the gradient of the log-likelihood, and nothing in the gradient warns of these boundaries. On these data almost every NUTS transition diverges, and two runs with different seeds give noticeably different intervals. A slice sampler that updates one value at a time needs no gradient: when it proposes a point outside the boundaries, it shrinks its search interval and tries again. SliceSampling.jl provides one that Turing can use; add it with `using Pkg; Pkg.add("SliceSampling")`.

The sampler has to start where every case has a possible infector. Drawing each delay from its prior rarely gives such a point once there are more than a few households, and `InitFromPrior()` fails on the data above. The function below builds a starting point one household at a time. The case with the earliest onset gets a delay drawn from the incubation distribution. Each later case gets an infection time during that first case's infectious period and before their own onset. Such a time always exists: the first case was infected before their own onset, which came no later than everyone else's. Change it if the infectious period in your model starts later than infection or varies between cases:

```@example household_unobserved
function starting_delays(rng, household_of, onset, infected, incubation, infectious_period)
    delay = similar(onset, length(infected))
    for h in unique(household_of[infected])
        cases = filter(k -> household_of[infected[k]] == h, eachindex(infected))
        sort!(cases; by = k -> onset[infected[k]])
        first_infection = onset[infected[cases[1]]] - rand(rng, incubation)
        delay[cases[1]] = onset[infected[cases[1]]] - first_infection
        for k in cases[2:end]
            latest = min(first_infection + infectious_period, onset[infected[k]])
            infection = first_infection + rand(rng) * (latest - first_infection)
            delay[k] = onset[infected[k]] - infection
        end
    end
    return delay
end
nothing # hide
```

`InitFromParams` passes the starting point to `sample`, and `RandPermGibbs` updates the parameters one at a time in random order, each with a slice sampler:

```@example household_unobserved
using SliceSampling

start = InitFromParams((;
    log_rate = -1.0,
    delay = starting_delays(StableRNG(1), household_of, onset, infected, LogNormal(1.5, 0.5), 6.0),
))
augmented_chain = sample(
    StableRNG(6), household_fit_augmented(household_of, onset, is_index, infected),
    externalsampler(RandPermGibbs(SliceSteppingOut(1.0))), 1000;
    initial_params = start, progress = false
)

mean_interval = exp.(-vec(augmented_chain[:log_rate])[201:end])  # drop 200 draws of burn-in
quantile(mean_interval, [0.025, 0.5, 0.975])
```

The posterior median is close to the true 6 days, estimated with every case's infection time itself unobserved. As in the example with observed infection times, one chain of 1000 draws keeps this page fast; for a real analysis, run several chains for longer and check convergence.

[`pairwise_surv_loglik_change`](@ref) gives the change in log-likelihood from moving one case's infection time. This allows Metropolis-within-Gibbs over the infection times without Turing. A proposal for case `j` moves their infection time and their removal time with it, and the loop rebuilds the layout when it accepts one. The contact rate is updated once per sweep from the full likelihood:

```@example household_unobserved
using Random

function household_gibbs(rng, data, onset, infected, log_rate, nsweeps)
    incubation = LogNormal(1.5, 0.5)
    rule = EarliestInfected()
    layout = compile_household_pairs(data; condition_on = rule)
    draws = Float64[]
    for sweep in 1:nsweeps
        kernel = Exponential(exp(-log_rate))
        for j in shuffle(rng, infected)
            proposal = data.infection_time[j] + 0.5 * randn(rng)
            onset[j] > proposal || continue
            change = pairwise_surv_loglik_change(
                kernel, data, layout, j, proposal; condition_on = rule
            )
            log_prior_ratio = logpdf(incubation, onset[j] - proposal) -
                logpdf(incubation, onset[j] - data.infection_time[j])
            if log(rand(rng)) < change + log_prior_ratio
                data.infection_time[j] = proposal
                data.removal_time[j] = proposal + 6.0
                layout = compile_household_pairs(data; condition_on = rule)
            end
        end
        proposal = log_rate + 0.2 * randn(rng)
        change = pairwise_surv_loglik(Exponential(exp(-proposal)), data, layout) -
            pairwise_surv_loglik(kernel, data, layout)
        prior_ratio = logpdf(Normal(-1, 1), proposal) - logpdf(Normal(-1, 1), log_rate)
        log(rand(rng)) < change + prior_ratio && (log_rate = proposal)
        push!(draws, exp(-log_rate))
    end
    return draws
end

gibbs_start = augmented_infections(
    household_of, onset, is_index, infected,
    starting_delays(StableRNG(1), household_of, onset, infected, LogNormal(1.5, 0.5), 6.0)
)
gibbs_draws = household_gibbs(StableRNG(7), gibbs_start, onset, infected, -1.0, 1000)
quantile(gibbs_draws[201:end], [0.025, 0.5, 0.975])
```
