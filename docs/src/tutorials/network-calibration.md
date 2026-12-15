# Neural posterior estimation on a large network

The [pairwise likelihood on a network](@ref "Fitting on a network") applies when infection times are observed. Often the data are something else, such as the number of cases reported each week, and the likelihood of such data on a large network is intractable. Simulation is still feasible, and the posterior can be learned from simulations. This page shows neural posterior estimation with [NeuralEstimators.jl](https://github.com/msainsburydale/NeuralEstimators.jl) on weekly reported counts from a large network, with two parameters. We draw parameters from the prior and simulate a dataset for each. A neural network then learns to map a dataset to a posterior distribution for the parameters, here a Gaussian mixture, by maximising the posterior density of the true parameters over the simulations. Once trained, it gives the posterior for any dataset without further simulation. We hold out a separate set of simulations during training. The loss on that set shows whether training is still improving or has begun to overfit. The calibration check below tests the trained estimator. [Screening and fitting a large network by history matching and ABC](@ref) shows history matching and ABC from a table of simulations on the same model.

## The model and the data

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

## Simulating and training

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

## Checking by simulation-based calibration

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

## The posterior for the data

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

## Choices to revisit

- The summary: weekly log counts keep the timing. Daily counts from the same simulations gave no narrower posterior with 10,000 simulations.
- The number of simulations: the output above shows how the width of the posterior and the calibration change with it. The right number depends on the model and the data.
- The architecture and the number of epochs: both are fixed here. The validation loss during training can guide changes to them.
- Model discrepancy: the data here come from the model. Real data would not, and the check above says nothing about a misspecified model.
