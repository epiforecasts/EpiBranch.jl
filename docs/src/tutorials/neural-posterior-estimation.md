# Neural posterior estimation

Neural posterior estimation trains a network on simulated data sets to return an approximate posterior for a new data set ([Papamakarios and Murray, 2016](https://arxiv.org/abs/1605.06376); [Radev et al., 2020](https://arxiv.org/abs/2003.06281); reviewed by [Cranmer et al., 2020](https://arxiv.org/abs/1911.01429) and [Zammit-Mangion et al., 2025](https://arxiv.org/abs/2404.12484)). It needs only a simulator and applies where the likelihood cannot be written down or is too costly to evaluate. We draw parameters from the prior and simulate a data set for each. A neural network then learns to map a data set to a posterior distribution for the parameters by maximising the posterior density of the true parameters over the simulations. Training is a one-off cost. After it, a posterior for a new data set within the training range takes under a second, which makes it practical to check the method on thousands of simulated data sets. The posterior is an approximation and needs checking, and on this page it is checked in two ways: by simulation-based calibration, and against a likelihood-based fit where one exists.

The page has two examples, both using [NeuralEstimators.jl](https://github.com/msainsburydale/NeuralEstimators.jl). The first has no likelihood: weekly reported counts from a large network. It explains the method, and its code runs when the documentation is built. The second simulates household studies from symptom onsets and checks the estimator against the exact fit with the slice sampler from [Fitting with unobserved infection times](@ref). Its code is not run when the documentation is built, because training the networks at the size shown takes over an hour.

## Weekly counts on a large network

The [pairwise likelihood on a network](@ref "Fitting on a network") applies when infection times are observed. Often the data are something else, such as the number of cases reported each week, and the likelihood of such data on a large network is intractable. Simulation is still feasible, and the posterior can be learned from simulations. Here the posterior is a Gaussian mixture, for weekly reported counts with two parameters. We hold out a separate set of simulations during training. The loss on that set shows whether training is still improving or has begun to overfit. The calibration check below tests the trained estimator.

### The model and the data

The network is a random graph of 10,000 people with about six contacts each. Each outbreak starts from three cases, and each case is infectious for `D` days. The mean contact interval `θ` and the infectious period `D`, both in days, are the two parameters to infer. The prior is log-uniform on `θ` from 10 to 60 days and uniform on `D` from 3 to 14 days, so the estimator works with `log θ` and `D`. The data are the cases reported in each of 12 weeks, each case reported with probability 0.3, summarised as `log(1 + count)`.

```@example netcal
using EpiBranch
using Distributions
using Graphs
using Statistics
using StableRNGs
using NeuralEstimators
using Lux
using Enzyme

n_people = 10_000
network = erdos_renyi(n_people, 3 * n_people; rng = StableRNG(1))
n_weeks = 12
reporting = 0.3

function reported_counts(θ, D, rng)
    model = ModelSpec(NetworkProcess(network, Exponential(θ));
        progression = [Transition(:recovered; from = :infection,
            delay = D, terminal = true)])
    state = simulate(model; n_initial = 3, rng = rng)
    weekly = zeros(Int, n_weeks)
    for person in individuals(state)
        t = person.infection_time           # NaN for people never infected
        if !isnan(t) && t < 7 * n_weeks
            weekly[floor(Int, t / 7) + 1] += 1
        end
    end
    return [rand(rng, Binomial(k, reporting)) for k in weekly]
end

# n draws from the prior and one simulated dataset for each, in columns.
function simulate_table(n, tag)
    logθ = rand(StableRNG(hash((tag, :logθ))), Uniform(log(10), log(60)), n)
    D = rand(StableRNG(hash((tag, :D))), Uniform(3, 14), n)
    Z = Matrix{Float32}(undef, n_weeks, n)
    Threads.@threads for i in 1:n
        Z[:, i] = log1p.(reported_counts(exp(logθ[i]), D[i], StableRNG(hash((tag, i)))))
    end
    return NamedMatrix(logθ = logθ, D = D), Z
end

θ_true, D_true = 35.0, 8.0
z_obs = Float32.(log1p.(reported_counts(θ_true, D_true, StableRNG(100))))
println("Reported cases: ", round.(Int, expm1.(z_obs)))
```

We use `θ_true` and `D_true` only to generate the data and to check the result against them. The analysis treats the network, the reporting probability, the three index cases and the 12-week window as known.

### Simulating and training

The largest table has 10,000 simulations. The smaller ones are its first 1,000 and 3,000 rows, which means the three estimators differ only in the number of simulations they see. A tenth as many separate simulations are held out for validation during training. Another 500 simulations, never used in training, are the test set for the calibration check.

```@example netcal
sizes = [1_000, 3_000, 10_000]
θ_all, Z_all = simulate_table(maximum(sizes), :train)
θ_val_all, Z_val_all = simulate_table(maximum(sizes) ÷ 10, :validation)
θ_test, Z_test = simulate_table(500, :test)
nothing # hide
```

The summary network is a small multilayer perceptron from the 12 weekly values to six summaries. It first divides the log counts, which reach about 7, by 5: without this the training loss became `NaN` in the first epoch. The posterior is a Gaussian mixture conditioned on the summaries. The networks are trained one after another: the training already uses all the threads, and several trainings at once ran much more slowly per epoch.

```@example netcal
function fit_estimator(n)
    summary_network = Lux.Chain(Lux.WrappedFunction(x -> x ./ 5.0f0),
        Lux.Dense(n_weeks, 64, relu), Lux.Dense(64, 64, relu), Lux.Dense(64, 6))
    estimator = LuxEstimator(PosteriorEstimator(summary_network, 2; num_summaries = 6))
    nv = n ÷ 10
    return train(estimator,
        θ_all[:, 1:n], θ_val_all[:, 1:nv], Z_all[:, 1:n], Z_val_all[:, 1:nv];
        epochs = 100, verbose = false, use_gpu = false, savepath = nothing)
end

estimators = Dict(n => fit_estimator(n) for n in sizes)
nothing # hide
```

### Checking by simulation-based calibration

If the estimator is calibrated, then for datasets simulated from parameters drawn from the prior, the 90% posterior interval contains the true parameter 90% of the time. For each test dataset we draw 1,000 posterior samples, take the 5% and 95% quantiles and record whether the true value lies between them. The posterior standard deviation, compared with the standard deviation of the prior, shows how much the data narrow the parameter. Both are averaged over the test set, on the scale of `log θ` and `D`.

```@example netcal
prior_sd = [(log(60) - log(10)) / sqrt(12), (14 - 3) / sqrt(12)]

function calibration(estimator)
    samples = sampleposterior(estimator, Z_test; N = 1000, use_gpu = false)
    truth = Matrix(θ_test)
    inside = [mean(quantile(samples[j][p, :], 0.05) <= truth[p, j] <=
                   quantile(samples[j][p, :], 0.95) for j in eachindex(samples))
              for p in 1:2]
    ratio = [mean(std(samples[j][p, :]) for j in eachindex(samples)) / prior_sd[p]
             for p in 1:2]
    return (coverage = inside, sd_ratio = ratio)
end

for n in sizes
    c = calibration(estimators[n])
    println(n, " simulations: coverage of the 90% interval for log θ and D = ",
        round.(c.coverage, digits = 3), ", posterior sd / prior sd = ", round.(c.sd_ratio, digits = 2))
end
```

With 500 test datasets the Monte Carlo error of a coverage near 0.9 is about 0.013. A coverage within about 0.03 of 0.9 is close to calibrated. A coverage below 0.9 means the posterior is somewhat too narrow, and one above means it is too wide. In a run of this page the coverage rose from between 0.80 and 0.86 with 1,000 simulations to about 0.89 with 10,000, and the posterior standard deviation fell as simulations were added, most for `D`. The posterior is too narrow with few simulations, so the number needed should be checked this way. The numbers are from one run and will differ a little between runs.

### The posterior for the data

The estimator trained on the largest table gives the posterior for the observed counts. We can compare it with the values used to generate them.

```@example netcal
using CairoMakie

post = sampleposterior(estimators[maximum(sizes)], reshape(z_obs, :, 1); N = 5000, use_gpu = false)
fig = Figure(size = (700, 300))
for (col, (label, draws, truth)) in enumerate([
    ("θ (days)", exp.(post[1, :]), θ_true), ("D (days)", post[2, :], D_true)])
    ax = Axis(fig[1, col]; xlabel = label, ylabel = "Posterior density")
    hist!(ax, draws; bins = 40, normalization = :pdf)
    vlines!(ax, [truth]; color = :red)
end
fig
```

The red lines are the values that generated the data. A single dataset cannot show calibration. The check above does that.

### Choices to revisit

- The summary: weekly log counts keep the timing. Daily counts from the same simulations gave no narrower posterior with 10,000 simulations.
- The number of simulations: the output above shows how the width of the posterior and the calibration change with it. The right number depends on the model and the data.
- The architecture and the number of epochs: both are fixed here. The validation loss during training can guide changes to them.
- Model discrepancy: the data here come from the model. Real data would not, and the check above says nothing about a misspecified model.

## Households from symptom onsets

Where a likelihood exists, the posterior from the estimator can be compared with an exact one. This example simulates household studies with EpiBranch, trains posterior estimators on them and checks them, by simulation-based calibration and against a slice sampler on the household pairwise likelihood. The results quoted come from running the code at the size shown. `test/npe/run.jl` runs a small version of it.

```julia
using EpiBranch, Distributions, StableRNGs, Random, Statistics
using NeuralEstimators, Flux, CairoMakie
using Turing, SliceSampling, MCMCDiagnosticTools
```

Start Julia with several threads (`julia -t 4`) so that the simulations run in parallel.

### The household model and the data

A study recruits households of two to five people, each with one index case. Within a household, the contact interval is Weibull with shape 1.5 and an unknown scale. Each case is infectious for a Gamma-distributed period with an unknown mean. Each symptom onset is reported with an unknown probability, and a household enters the study only if its index case's onset is reported. The incubation period, from infection to onset, is log-normal and known. The three unknowns are the contact-interval scale and the mean infectious period (both in days) and the reporting probability. Each has a uniform prior: 2 to 10 days, 3 to 10 days and 0.3 to 1.

The study records, for each household, its size, the number of reported onsets after the index case's, and the time of each from the index case's onset. Infection times, who infected whom, the infectious periods and the unreported onsets are not observed. With onsets missing at random, the likelihood of these records has no closed form, and the estimator is trained on simulations instead.

`household_study` simulates one study of `n_households` recruited households and returns its records as a matrix with one column per household. It takes its own RNG. `clinical_presentation` gives every case an onset; the reporting is applied to the onsets afterwards.

```julia
const MAX_SIZE = 5

function household_study(rng, θ, n_households)
    Z = zeros(Float32, MAX_SIZE + 1, n_households)
    recruited = 0
    while recruited < n_households
        batch = n_households - recruited
        sizes = rand(rng, 2:MAX_SIZE, batch)
        model = ModelSpec(HouseholdProcess(sizes, Weibull(1.5, θ[1]));
            progression = [Transition(:recovered; from = :infection,
                delay = Gamma(6, θ[2] / 6), terminal = true)],
            attributes = clinical_presentation(incubation_period = LogNormal(1.2, 0.4)))
        data = household_infections(simulate(model; rng = rng), model;
            host_times = (:onset_time,))
        onset = data.host_times.onset_time
        for h in 1:batch
            members = findall(==(h), data.household_of)
            index = only(filter(i -> data.is_index[i], members))
            rand(rng) < θ[3] || continue
            recruited += 1
            secondary = [onset[i] - onset[index] for i in members
                if i != index && !isnan(onset[i]) && rand(rng) < θ[3]]
            sort!(secondary)
            Z[1, recruited] = sizes[h]
            Z[2, recruited] = length(secondary)
            Z[3:(2 + length(secondary)), recruited] = secondary
        end
    end
    return Z
end
```

NeuralEstimators.jl asks for a `sampler` that draws parameters from the prior, one column each, and a `simulator` that turns them into a vector of data sets. The simulator draws a seed and a study size for each column on the main thread, and then simulates the studies with `Threads.@threads`.

Train on study sizes a little beyond the largest one you will fit. Here the estimator is used for studies of 10 to 160 households and trained on 10 to 200.

```julia
sampler(K) = vcat((2 .+ 8 .* rand(Float32, K))', (3 .+ 7 .* rand(Float32, K))',
    (0.3 .+ 0.7 .* rand(Float32, K))')

function simulator(θ::AbstractMatrix; sizes = 10:200)
    seeds = rand(UInt, size(θ, 2))
    n = rand(sizes, size(θ, 2))
    Z = Vector{Matrix{Float32}}(undef, size(θ, 2))
    Threads.@threads for k in axes(θ, 2)
        Z[k] = household_study(StableRNG(seeds[k]), θ[:, k], n[k])
    end
    return Z
end
```

### The estimator

A study is a set of exchangeable households, a structure suited to a DeepSet ([Zaheer et al., 2017](https://arxiv.org/abs/1703.06114); for parameter estimation, [Sainsbury-Dale et al., 2024](https://arxiv.org/abs/2208.12942)): the inner network `ψ` summarises each household, the summaries are averaged over the households, and the outer network maps the average to the summaries that condition the posterior. `condition_on_sample_size = true` passes the number of households to the outer network. `PosteriorEstimator` puts a normalising flow on top, standardises the data, and keeps the posterior draws inside `lower` and `upper`. `make_estimator(d)` builds one for the first `d` parameters.

```julia
function make_estimator(d)
    ψ = Chain(Dense(MAX_SIZE + 1, 64, relu), Dense(64, 64, relu))
    network = DeepSet(ψ; latent_dim = 64, output_dim = 64, condition_on_sample_size = true)
    return PosteriorEstimator(d, network; num_summaries = 64,
        lower = [2, 3, 0.3][1:d], upper = [10, 10, 1][1:d])
end
```

### Training

Each estimator is trained on 100,000 simulated studies, with 10,000 more for validation. Training stops when the validation risk has not improved for `stopping_epochs` epochs, or after 100 epochs. `train` returns the estimator with the best validation risk and, with `savepath`, stores it, so that `loadestimator(make_estimator(d), savepath)` restores it in a later session.

Approximate posteriors from neural estimators are often too narrow ([Hermans et al., 2022](https://arxiv.org/abs/2110.06581)), and averaging the posteriors of several networks trained separately is one of the remedies they found. `train_estimator` trains one network; three trained with different seeds make an ensemble. For `d = 2` the reporting probability is fixed at 1, which is used in the comparison below.

```julia
function train_estimator(seed, d; K = 100_000)
    Random.seed!(seed)
    prior(K) = sampler(K)[1:d, :]
    studies(θ) = simulator(d == 3 ? θ : vcat(θ, ones(Float32, 1, size(θ, 2))))
    θ_train, θ_val = prior(K), prior(K ÷ 10)
    Z_train, Z_val = studies(θ_train), studies(θ_val)
    return train(make_estimator(d), θ_train, θ_val, Z_train, Z_val;
        batchsize = 1024, stopping_epochs = 20, optimiser = Adam(1e-3),
        savepath = "npe_estimator_$(d)_$(seed)")
end

members = [train_estimator(seed, 3) for seed in 1:3]
```

Simulating the 110,000 studies takes about a minute on 12 threads. An epoch of training takes about 18 seconds on 12 threads, and the networks here stopped early after 54 to 68 epochs, about 20 minutes each. Train one network at a time with all the threads: four trained at once on 12 cores took about 17 times longer per epoch.

### Using the estimator

`sampleposterior` returns draws for one data set or for a vector of them, as an array of parameters by draws by data sets. The ensemble posterior pools equal numbers of draws from each member.

```julia
pooled(members, Z, N) =
    cat((sampleposterior(e, Z; N = N ÷ length(members)) for e in members)...; dims = 2)

θ_true = sampler(1)
Z = simulator(θ_true; sizes = 80:80)
draws = pooled(members, Z, 999)[:, :, 1]
(truth = θ_true[:, 1], median = median.(eachrow(draws)),
    lower = quantile.(eachrow(draws), 0.05), upper = quantile.(eachrow(draws), 0.95))
```

To analyse real data, put it in the same layout as `Z`, a matrix with one column per household. The checks below hold only for data that look like the training simulations ([Schmitt et al., 2023](https://arxiv.org/abs/2112.08866); section 2.8 of [Zammit-Mangion et al., 2025](https://arxiv.org/abs/2404.12484)). On data the model cannot produce, a neural estimator still returns a posterior, with no warning. Before trusting it, check that the number of households is within the training range and that summaries of the data, such as the share of households with a reported secondary case and the spread of onset times, fall within the range of the simulated studies.

### Checking the households by simulation-based calibration

Simulation-based calibration ([Talts et al., 2018](https://arxiv.org/abs/1804.06788)) draws parameters from the prior, simulates a study from each, and finds the rank of each true value among the posterior draws. If the posterior is calibrated, the ranks are uniform. `sbc` checks 1,000 studies of `n` households. It also returns the coverage of the 90% interval and the posterior standard deviation over the prior's, averaged over the studies.

```julia
prior_sd = Float32[8, 7, 0.7] ./ sqrt(12)

function sbc(members, n; K_sbc = 1000, N = 999)
    θ = sampler(K_sbc)
    draws = pooled(members, simulator(θ; sizes = n:n), N)
    ranks = [count(<(θ[i, k]), draws[i, :, k]) for i in 1:3, k in 1:K_sbc]
    coverage = [mean(quantile(draws[i, :, k], 0.05) < θ[i, k] < quantile(draws[i, :, k], 0.95)
        for k in 1:K_sbc) for i in 1:3]
    contraction = [mean(std(draws[i, :, k]) for k in 1:K_sbc) / prior_sd[i] for i in 1:3]
    return (; n, ranks = ranks ./ (size(draws, 2) + 1), coverage, contraction)
end

results = [sbc(members, n) for n in (10, 20, 40, 80, 160)]
```

Uniformity is easiest to judge from the difference between the empirical distribution function of the ranks and that of a uniform distribution, with a band that a uniform sample stays inside with probability 0.95 over the whole range ([Säilynoja et al., 2022](https://arxiv.org/abs/2103.10522)). The band is found by simulation: pointwise intervals are widened until 95% of uniform samples of the same size lie inside them everywhere.

```julia
grid = range(0, 1; length = 101)[2:(end - 1)]
ecdf_difference(r) = [mean(r .<= z) - z for z in grid]
uniform = [ecdf_difference(rand(1000)) for _ in 1:4000]
function band(level)
    columns = [getindex.(uniform, j) for j in eachindex(grid)]
    return quantile.(columns, level / 2), quantile.(columns, 1 - level / 2)
end
level = 0.05
while (b = band(level); mean(all(b[1] .<= u .<= b[2]) for u in uniform)) < 0.95
    global level /= 1.25
end
lower, upper = band(level)

fig = Figure(size = (1150, 340))
labels = ["contact-interval scale", "mean infectious period", "reporting probability"]
for i in 1:3
    ax = Axis(fig[1, i]; title = labels[i], xlabel = "fractional rank",
        ylabel = i == 1 ? "ECDF difference" : "")
    band!(ax, collect(grid), lower, upper; color = (:grey, 0.3))
    hlines!(ax, 0; color = :grey50)
    for r in results
        lines!(ax, collect(grid), ecdf_difference(r.ranks[i, :]); label = "$(r.n) households")
    end
end
Legend(fig[1, 4], content(fig[1, 1]); framevisible = false)
fig
```

![Difference between the empirical distribution function of the ranks and the uniform one, for each parameter at five study sizes, with a simultaneous 95% band](../assets/tutorials/npe-sbc-ecdf.png)

The curves stay near the band for the reporting probability at every size. For the mean infectious period they are below zero at every size, and the curves for 80 and 160 households leave the band. A curve below zero means true values rank high among the draws: the posterior of the infectious period sits slightly too low. The curve for the contact-interval scale leaves the band at 10 and at 80 households. The bias is small next to the width of the posterior, but it is systematic, and more training data or longer training are the first things to try.

Coverage of the 90% interval, with a Monte Carlo standard error of about 0.01 for 1,000 studies:

| Households | Scale | Infectious period | Reporting |
|-----------:|------:|------------------:|----------:|
| 10         | 0.88  | 0.90              | 0.89      |
| 20         | 0.90  | 0.90              | 0.90      |
| 40         | 0.89  | 0.89              | 0.91      |
| 80         | 0.90  | 0.92              | 0.89      |
| 160        | 0.92  | 0.92              | 0.90      |

A calibration check passes for the prior itself, because the prior is calibrated by construction ([Modrák et al., 2023](https://arxiv.org/abs/2211.02383)), and coverage cannot tell an estimator that learnt little from one that learnt a lot. The posterior standard deviation over the prior's shows how much the data narrow the posterior:

| Households | Scale | Infectious period | Reporting |
|-----------:|------:|------------------:|----------:|
| 10         | 0.59  | 0.80              | 0.59      |
| 20         | 0.49  | 0.71              | 0.49      |
| 40         | 0.38  | 0.60              | 0.38      |
| 80         | 0.29  | 0.49              | 0.29      |
| 160        | 0.23  | 0.42              | 0.23      |

The posterior narrows as the study grows, least for the infectious period. A single network gave nearly the same results from 40 households up. In smaller studies its intervals were too narrow for all three parameters, in the direction Hermans et al. warn of: at 10 households its coverage was 0.85, 0.88 and 0.86, against 0.88, 0.90 and 0.89 for the ensemble, and at 20 households it was about 0.88 for each, against about 0.90.

### Comparison with a likelihood-based fit

Calibration over the prior can hide a posterior that is wrong for particular data sets. Where a likelihood exists, the posterior can be compared with one from MCMC. With every onset reported, the records are the onsets of all cases, and the household pairwise likelihood (see [Households](households.md)) gives the posterior when the infection times and infectious periods are sampled along with the parameters. The comparison uses an estimator trained with the reporting probability fixed at 1, against a slice sampler on that likelihood.

`reported_study` simulates a fully reported study and returns the household of each person, the onset times and the index cases. `records` turns these into the layout the estimator takes.

```julia
function reported_study(rng, θ, n_households)
    sizes = rand(rng, 2:MAX_SIZE, n_households)
    model = ModelSpec(HouseholdProcess(sizes, Weibull(1.5, θ[1]));
        progression = [Transition(:recovered; from = :infection,
            delay = Gamma(6, θ[2] / 6), terminal = true)],
        attributes = clinical_presentation(incubation_period = LogNormal(1.2, 0.4)))
    data = household_infections(simulate(model; rng = rng), model;
        host_times = (:onset_time,))
    return data.household_of, data.host_times.onset_time, data.is_index
end

function records(household_of, onset, is_index)
    n = maximum(household_of)
    Z = zeros(Float32, MAX_SIZE + 1, n)
    for h in 1:n
        members = findall(==(h), household_of)
        index = only(filter(i -> is_index[i], members))
        secondary = sort([onset[i] - onset[index] for i in members
            if i != index && !isnan(onset[i])])
        Z[1, h] = length(members)
        Z[2, h] = length(secondary)
        Z[3:(2 + length(secondary)), h] = secondary
    end
    return Z
end
```

The Turing model samples the delay from infection to onset and the infectious period of each case, and adds the pairwise log-likelihood of the infection times. The likelihood conditions on the recruited index cases, as the simulation recruits them: each index case is infected first in its household, and every other infection must come from someone infectious at the time. Starting values must satisfy this, or the likelihood is zero. `starting_delays` infects each index case before every onset in its household and the others while it is still infectious.

```julia
@model function household_reference(household_of, onset, is_index, infected)
    scale ~ Uniform(2, 10)
    infectious ~ Uniform(3, 10)
    delay ~ filldist(LogNormal(1.2, 0.4), length(infected))
    period ~ filldist(Gamma(6, 1 / 6), length(infected))
    T = promote_type(eltype(delay), typeof(infectious))
    infection_time = fill(T(NaN), length(household_of))
    removal_time = fill(T(NaN), length(household_of))
    infection_time[infected] .= onset[infected] .- delay
    removal_time[infected] .= infection_time[infected] .+ infectious .* period
    data = HouseholdInfections(household_of, infection_time, infection_time, removal_time,
        is_index)
    layout = compile_household_pairs(data)
    Turing.@addlogprob! pairwise_surv_loglik(Weibull(1.5, scale), data, layout)
end

function starting_delays(rng, household_of, onset, is_index, infected; window = 9.0)
    delay = zeros(length(infected))
    for h in unique(household_of[infected])
        cases = filter(k -> household_of[infected[k]] == h, eachindex(infected))
        index = only(filter(k -> is_index[infected[k]], cases))
        first_infection = minimum(onset[infected[cases]]) - rand(rng, LogNormal(1.2, 0.4))
        delay[index] = onset[infected[index]] - first_infection
        for k in cases
            k == index && continue
            latest = min(first_infection + window, onset[infected[k]])
            delay[k] = onset[infected[k]] -
                       (first_infection + rand(rng) * (latest - first_infection))
        end
    end
    return delay
end

function reference_chain(rng, household_of, onset, is_index; draws = 4000, burnin = 1000)
    infected = findall(!isnan, onset)
    start = InitFromParams((; scale = 6.0, infectious = 9.5,
        delay = starting_delays(rng, household_of, onset, is_index, infected),
        period = ones(length(infected))))
    chain = sample(rng, household_reference(household_of, onset, is_index, infected),
        externalsampler(RandPermGibbs(SliceSteppingOut(1.0))), draws;
        initial_params = start, progress = false)
    return hcat(vec(chain[:scale]), vec(chain[:infectious]))[(burnin + 1):end, :]
end
```

Each of 10 data sets of 40 households gets two chains and 4,000 posterior draws from the two-parameter estimator.

```julia
reporting_estimator = train_estimator(1, 2)
comparison = map(1:10) do r
    rng = StableRNG(hash((:reference_data, r)))
    θ = [2 + 8 * rand(rng), 3 + 7 * rand(rng)]
    household_of, onset, is_index = reported_study(rng, [θ; 1.0], 40)
    chains = [reference_chain(StableRNG(hash((:reference_chain, r, c))),
        household_of, onset, is_index) for c in 1:2]
    mcmc = cat(chains...; dims = 3)
    npe = sampleposterior(reporting_estimator, [records(household_of, onset, is_index)];
        N = 4000)[:, :, 1]
    q = (0.05, 0.5, 0.95)
    (; θ, rhat = rhat(permutedims(mcmc, (1, 3, 2))),
        mcmc = [quantile(vec(mcmc[:, i, :]), q) for i in 1:2],
        npe = [quantile(npe[i, :], q) for i in 1:2])
end

fig = Figure(size = (900, 340))
for (i, label) in enumerate(labels[1:2])
    ax = Axis(fig[1, i]; title = label, xlabel = "data set", ylabel = i == 1 ? "days" : "",
        xticks = 1:10)
    for (k, c) in enumerate(comparison)
        for (fit, shift, colour) in ((c.mcmc, -0.15, :black), (c.npe, 0.15, Makie.wong_colors()[1]))
            rangebars!(ax, [k + shift], [fit[i][1]], [fit[i][3]]; color = colour, linewidth = 2)
            scatter!(ax, [k + shift], [fit[i][2]]; color = colour)
        end
        scatter!(ax, [k], [c.θ[i]]; marker = :xcross, color = Makie.wong_colors()[6], markersize = 9)
    end
end
Legend(fig[1, 3],
    [LineElement(color = :black, linewidth = 2), LineElement(color = Makie.wong_colors()[1], linewidth = 2),
        MarkerElement(marker = :xcross, color = Makie.wong_colors()[6])],
    ["slice sampler", "neural estimator", "true value"]; framevisible = false)
fig
```

![Posterior medians and 90% intervals from the slice sampler and the neural estimator for 10 fully reported data sets, with the true values](../assets/tutorials/npe-reference.png)

The two agree closely. For the contact-interval scale the 5%, 50% and 95% quantiles differ by 0.15 days or less in eight data sets; in data set 7 the estimator's median and 95% point are 0.4 and 0.6 days higher, and in data set 2 its 5% point and median are 0.3 and 0.2 days lower. For the infectious period the quantiles differ by at most 0.5 days, and the neural estimator's intervals are usually a little wider at the lower end, by up to 0.3 days. Both fits miss the true infectious period in data sets 4 and 9 in the same way. Two misses among 20 intervals of 90% is what correct posteriors give. The chains gave R-hat at most 1.01 and at least 97 effective draws per parameter, enough to compare quantiles to within a few tenths of a day. Each chain took 25 to 40 minutes, against under a second for the neural estimator once trained.

## If the checks fail

If an estimator fails these checks, train on more simulations, train for longer, or widen the range of data sizes, and check again. In the network example the number of simulations is the first thing to change. In the household example a larger `stopping_epochs` and more members in the ensemble also apply. A check that passes says that the estimator is accurate for data from the model; it says nothing about whether the model fits the data.
