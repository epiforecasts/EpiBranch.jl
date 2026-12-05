# Neural posterior estimation

Neural posterior estimation trains a network on simulated studies to return the posterior of the parameters for any new data set. Once trained, one network gives a posterior in about 30 ms, at any study size within its training range. This makes it the cheapest calibrated method for household studies analysed from symptom onsets, and for small daily counts, when many data sets must be analysed.

This page simulates household studies with EpiBranch, trains a posterior estimator on them with [NeuralEstimators.jl](https://github.com/msainsburydale/NeuralEstimators.jl), checks it by simulation-based calibration, and then shows how to train on a GPU. NeuralEstimators.jl is used directly: EpiBranch provides the simulator and nothing else. The code on this page is not run when the documentation is built, because training takes minutes.

```julia
using EpiBranch, Distributions, StableRNGs, DataFrames, Dates
using NeuralEstimators, Flux, Random, Statistics
```

Start Julia with several threads (`julia -t 4`) so that the simulations run in parallel.

## The model and the data

A study is a set of households, each of two to five people, with one index case each. Within a household, the contact interval is Weibull with shape 1.5 and an unknown scale, and each case is infectious for a Gamma-distributed period with an unknown mean. The two unknowns, the contact-interval scale and the mean infectious period (both in days), get uniform priors. The latent period to symptom onset is known. What the study records for each household is its size, the number of members with symptom onset, and the days from the first onset in the household to each later one. Infection times, who infected whom and the infectious periods are not observed.

`household_study` simulates one study and returns these records as a matrix with one column per household. It takes its own RNG, so a study depends only on its seed and its parameters, however many threads simulate it. A household with no onsets keeps zeros in the onset rows.

```julia
const MAX_SIZE = 5

function household_study(rng, θ, n_households)
    sizes = rand(rng, 2:MAX_SIZE, n_households)
    model = ModelSpec(HouseholdProcess(sizes, Weibull(1.5, θ[1]));
        progression = [
            Transition(:onset; from = :infection, delay = LogNormal(1.2, 0.4)),
            Transition(:recovered; from = :infection, delay = Gamma(6, θ[2] / 6),
                terminal = true)])
    df = linelist(simulate(model; rng = rng))
    Z = zeros(Float32, MAX_SIZE + 2, n_households)
    Z[1, :] = sizes
    for g in groupby(df, :household)
        days = sort!(Dates.value.(collect(skipmissing(g.date_onset))))
        isempty(days) && continue
        Z[2, g.household[1]] = length(days)
        Z[3:(2 + length(days)), g.household[1]] = days .- first(days)
    end
    return Z
end
```

NeuralEstimators.jl asks for a `sampler` that draws parameters from the prior and a `simulator` that turns a matrix of parameters, one column each, into a vector of data sets. The simulator draws a seed and a study size for each column on the main thread, and then simulates the studies with `Threads.@threads`.

Train on study sizes a little beyond the largest one you will fit. Here the estimator is used for studies of 10 to 160 households and trained on 10 to 200. The largest size in the training range is where the estimator is weakest, so a study at that size is not one to rely on.

```julia
sampler(K) = NamedMatrix(scale = 2 .+ 8 .* rand(Float32, K),
    infectious = 3 .+ 7 .* rand(Float32, K))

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

## The estimator

A study is a set of exchangeable households, so a [DeepSet](https://doi.org/10.1080/00031305.2023.2249522) fits: the inner network `ψ` summarises each household, the summaries are averaged over the households, and the outer network turns the average into the summaries that condition the posterior. Averaging loses the number of households, which sets how wide the posterior is, so `condition_on_sample_size = true` passes it to the outer network. `lower` and `upper` keep the posterior draws inside the prior's range.

```julia
ψ = Chain(Dense(MAX_SIZE + 2, 64, relu), Dense(64, 64, relu))
network = DeepSet(ψ; latent_dim = 64, output_dim = 64, condition_on_sample_size = true)
estimator = PosteriorEstimator(2, network; num_summaries = 64,
    lower = [2, 3], upper = [10, 10])
```

## Training

Simulate a fixed training set and a smaller validation set, then train. The settings that matter for speed and accuracy are `batchsize`, `stopping_epochs` and the learning rate:

- With the default batch size of 32, training on 100,000 studies takes about 35 minutes on one CPU thread.
- With `batchsize = 1024`, `stopping_epochs = 20` and `Adam(1e-3)` (`Adam(5e-4)` at 20,000 studies), it takes about 8 minutes on 4 threads, and the estimator was better calibrated.

```julia
Random.seed!(1)
K = 100_000
θ_train, θ_val = sampler(K), sampler(K ÷ 10)
Z_train, Z_val = simulator(θ_train), simulator(θ_val)
estimator = train(estimator, θ_train, θ_val, Z_train, Z_val;
    batchsize = 1024, stopping_epochs = 20, optimiser = Adam(1e-3))
```

`train` returns the estimator with the best validation risk, so keep its return value. `saveestimator` and `loadestimator` store and restore it between sessions.

## Using the estimator

`sampleposterior` returns draws for one data set or for a vector of them, as an array of parameters by draws by data sets.

```julia
θ_true = sampler(1)
Z = simulator(θ_true; sizes = 80:80)
draws = sampleposterior(estimator, Z; N = 1000)[:, :, 1]
(truth = θ_true[:, 1], mean = mean(draws; dims = 2)[:, 1],
    lower = quantile.(eachrow(draws), 0.05), upper = quantile.(eachrow(draws), 0.95))
```

To analyse real data, put it in the same layout as `Z` above, a matrix with one column per household.

## Checking by simulation-based calibration

An estimator trained on a finite set of simulations can be overconfident or biased, and the training risk does not show it. Simulation-based calibration does: draw parameters from the prior, simulate a study, and find the rank of the true value among the posterior draws. If the posterior is calibrated, the ranks are uniform. This check uses 1,000 new studies at each of several sizes, a χ² test of the ranks in 20 bins for each parameter, and the coverage of the 90% credible interval.

```julia
N, bins, K_sbc = 1000, 20, 1000

function sbc(estimator, n)
    θ = sampler(K_sbc)
    draws = sampleposterior(estimator, simulator(θ; sizes = n:n); N = N)
    ranks = [count(<(θ[i, k]), draws[i, :, k]) for i in 1:2, k in 1:K_sbc]
    pvalue = map(1:2) do i
        counts = [count(r -> fld(r * bins, N + 1) == b, ranks[i, :]) for b in 0:(bins - 1)]
        expected = K_sbc / bins
        ccdf(Chisq(bins - 1), sum((counts .- expected) .^ 2 ./ expected))
    end
    coverage = [mean(quantile(draws[i, :, k], 0.05) < θ[i, k] < quantile(draws[i, :, k], 0.95)
        for k in 1:K_sbc) for i in 1:2]
    return (; n, pvalue, coverage)
end

foreach(n -> println(sbc(estimator, n)), (10, 20, 40, 80, 160))
```

Each line gives the study size, the χ² p-value for each parameter and the coverage of the 90% interval for each parameter. With 10 cells (2 parameters at 5 sizes), one or two small p-values are expected by chance at the 5% level, so look for a pattern: p-values that are small at every size, or coverage far from 0.9. Coverage is typically weakest at 160 households. That is the edge of the training range, which is why the training sizes above run to 200.

If the estimator fails the check, train on more studies, train for longer (a larger `stopping_epochs`), or widen the range of study sizes, and check again.

## Training on a GPU

A GPU speeds up training on large training sets. Load CUDA.jl and cuDNN.jl, and wrap the data in `PackedReplicates`, which stores each set of studies as one array so that the transfer to the GPU is fast. `train` uses the GPU when one is available (`use_gpu = true` is the default).

```julia
using CUDA, cuDNN

estimator = train(estimator, θ_train, θ_val,
    PackedReplicates(Z_train), PackedReplicates(Z_val);
    batchsize = 1024, stopping_epochs = 20, optimiser = Adam(1e-3))
```

On an NVIDIA A40, training on 100,000 studies took about 3.5 minutes, after about 3 minutes of start-up for compiling and loading the GPU libraries. The GPU pays for itself from about 50,000 to 100,000 training studies. The simulation always runs on the CPU, so the threads still matter.
