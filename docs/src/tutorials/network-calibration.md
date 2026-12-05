# Screening and fitting large network models

On a large network no likelihood is cheap to evaluate, but simulation is. The cost of a run grows with the number of cases, at about 0.005 to 0.01 seconds per 1,000 cases, so thousands of simulations of a large network are affordable. This page uses simulations in two ways, on one model and one set of weekly reported counts:

- **History matching** uses a small number of simulations to rule out the parts of parameter space that cannot produce the data, before any expensive work.
- **ABC from a table of simulations** gives a posterior from one table of prior simulations, which is reused for every dataset.

Where a likelihood is available, as for [fitting on a network](@ref "Fitting on a network") with known infection times, use it. These methods are for data that a likelihood does not cover, such as counts of reported cases.

## The model and the data

The network is a random graph of 10,000 people with about six contacts each. Each outbreak starts from three cases, and each case is infectious for `D` days. The mean contact interval `θ` and the infectious period `D` are the two parameters to infer. The data are the cases reported in each of 12 weeks, each case reported with probability 0.3.

```@example netcal
using EpiBranch
using Distributions
using Graphs
using LinearAlgebra
using Statistics
using StableRNGs

n_people = 10_000
network = erdos_renyi(n_people, 3 * n_people; rng = StableRNG(1))
n_weeks = 12
reporting = 0.3

# Parameters are scaled to the unit square: θ from 10 to 60 days on a log
# scale, and D from 3 to 14 days.
natural(u) = (θ = 10 * 6^u[1], D = 3 + 11 * u[2])

function reported_counts(u, rng)
    par = natural(u)
    model = ModelSpec(NetworkProcess(network, Exponential(par.θ));
        progression = [Transition(:recovered; from = :infection,
            delay = par.D, terminal = true)])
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

# The summary used throughout: log(1 + count) in each week.
summary_of(counts) = log1p.(counts)

u_true = [0.55, 0.4]
z_obs = summary_of(reported_counts(u_true, StableRNG(100)))
println("Reported cases: ", round.(Int, expm1.(z_obs)))
```

`u_true` is used only to generate the data, so that the results can be compared with it. The noise in these counts is mostly a random shift in when the outbreak takes off, which is why the summary is on the log scale.

## History matching

History matching fits a cheap statistical model, an *emulator*, to the output of a few simulations. It then asks, for each point in parameter space, whether the observed summary is plausible given what the emulator predicts there. A point where it is not, by a wide margin, is ruled out. The method does not say where the parameters are, only where they are not.

First run the model at 160 points spread over the unit square, with a different seed for each.

```@example netcal
n_design = 160
design = rand(StableRNG(5), n_design, 2)
runs = Matrix{Float64}(undef, n_design, n_weeks)
Threads.@threads for i in 1:n_design
    runs[i, :] = summary_of(reported_counts(design[i, :], StableRNG(1000 + i)))
end
```

The emulator for each week's summary is a Gaussian process with a squared-exponential kernel. It is short enough to write out here. The noise variance is chosen from a short list by the marginal likelihood, and a prediction returns a mean and a variance that includes the simulation noise.

```@example netcal
function emulator(X, y; lengthscale = 0.25)
    kern(a, b) = exp(-sum(abs2, a .- b) / (2 * lengthscale^2))
    K = [kern(X[i, :], X[j, :]) for i in axes(X, 1), j in axes(X, 1)]
    m0, s2 = mean(y), var(y)
    # Choose the noise-to-signal ratio by marginal likelihood
    function marginal(noise)
        C = cholesky(Symmetric(s2 * (K + noise * I)))
        r = y .- m0
        return -0.5 * dot(r, C \ r) - sum(log, diag(C.L))
    end
    noise = argmax(marginal, (0.01, 0.03, 0.1, 0.3, 1.0))
    C = cholesky(Symmetric(s2 * (K + noise * I)))
    weights = C \ (y .- m0)
    return function (x)
        k = [s2 * kern(x, X[i, :]) for i in axes(X, 1)]
        return m0 + dot(k, weights), max(s2 * (1 + noise) - dot(k, C \ k), 1e-8)
    end
end

emulators = [emulator(design, runs[:, w]) for w in 1:n_weeks]
nothing # hide
```

The *implausibility* of a point is the largest, over weeks, of the distance between the observed summary and the emulator's mean, in units of the emulator's standard deviation. The emulator's variance already includes the noise between simulations at one point, which is the noise that separates the data from the mean. Points with an implausibility above 3 are ruled out.

```@example netcal
function implausibility(u, z, emulators)
    worst = 0.0
    for w in eachindex(z)
        mean_w, var_w = emulators[w](u)
        worst = max(worst, abs(z[w] - mean_w) / sqrt(var_w))
    end
    return worst
end

axis = range(0, 1; length = 60)
implausible = [implausibility([a, b], z_obs, emulators) for a in axis, b in axis]
println("Share of the prior not ruled out: ", round(mean(implausible .< 3), digits = 2))
println("Implausibility at the true parameters: ",
    round(implausibility(u_true, z_obs, emulators), digits = 2))
```

```@example netcal
using CairoMakie

fig = Figure(size = (500, 400))
ax = Axis(fig[1, 1]; xlabel = "θ (scaled)", ylabel = "D (scaled)")
hm = heatmap!(ax, axis, axis, min.(implausible, 6); colormap = :viridis)
contour!(ax, axis, axis, implausible; levels = [3.0], color = :white)
scatter!(ax, [u_true[1]], [u_true[2]]; color = :red, marker = :x, markersize = 14)
Colorbar(fig[1, 2], hm; label = "Implausibility")
fig
```

The white line bounds the region that is not ruled out, and the cross marks the parameters that generated the data. The next stage of work, a more expensive model or a finer fit, needs to cover only this region. History matching is usually run in waves: a second design of simulations is placed inside the region that remains, and the emulators are refitted there.

A point is ruled out when the emulator says its output is far from the data, so an emulator that is too confident rules out points it should not. To see how often that happens here, simulate data at random points and count how often the generating point is ruled out.

```@example netcal
wrongly_ruled_out = sum(1:40) do s
    u = rand(StableRNG(s), 2)
    z = summary_of(reported_counts(u, StableRNG(500 + s)))
    implausibility(u, z, emulators) > 3
end
println("Generating point ruled out in ", wrongly_ruled_out, " of 40 datasets")
```

A cut-off of 3 is a rule of thumb. A few wrongly ruled out points are expected from a cut-off at this level, and a larger design or a higher cut-off lowers the number.

## ABC from a table of simulations

For a posterior, simulate once from the prior and keep the parameters with the summary of each run. This table does not depend on the data, so it is made once and used for every dataset.

```@example netcal
n_table = 5000
table_u = rand(StableRNG(7), n_table, 2)
table_z = Matrix{Float64}(undef, n_table, n_weeks)
Threads.@threads for i in 1:n_table
    table_z[i, :] = summary_of(reported_counts(table_u[i, :], StableRNG(10_000 + i)))
end
```

ABC by rejection then keeps the rows whose summary is closest to the data. Here the distance is Euclidean after scaling each week by its standard deviation across the table, and the closest 2% of rows are kept. The kept rows are a sample from the approximate posterior.

```@example netcal
week_sd = vec(std(table_z; dims = 1))

function abc(z; keep = 0.02, skip = 0)
    dist = [i == skip ? Inf : norm((table_z[i, :] .- z) ./ week_sd) for i in 1:n_table]
    return table_u[partialsortperm(dist, 1:round(Int, keep * n_table)), :]
end

posterior = abc(z_obs)
for (j, name) in enumerate(("θ", "D"))
    lo, mid, hi = quantile(posterior[:, j], (0.05, 0.5, 0.95))
    println(name, " (scaled): median ", round(mid, digits = 2),
        ", 90% interval ", round(lo, digits = 2), " to ", round(hi, digits = 2),
        "; true ", u_true[j])
end
```

```@example netcal
fig = Figure(size = (500, 400))
ax = Axis(fig[1, 1]; xlabel = "θ (scaled)", ylabel = "D (scaled)",
    limits = (0, 1, 0, 1))
scatter!(ax, table_u[:, 1], table_u[:, 2]; color = (:grey, 0.15), markersize = 4)
scatter!(ax, posterior[:, 1], posterior[:, 2]; color = :steelblue, markersize = 5)
scatter!(ax, [u_true[1]], [u_true[2]]; color = :red, marker = :x, markersize = 14)
fig
```

The posterior is a band rather than a point. A longer infectious period and a longer mean contact interval can produce similar outbreaks, so the counts constrain a combination of the two better than each alone.

Because the table is reused, checking the method costs no new simulation. Treat each of the first 300 rows in turn as the data, leave it out of the table, and find the posterior. If the method is calibrated, the generating parameters fall inside the 90% interval in about 90% of datasets, and the squared distance from the posterior mean, in units of the posterior standard deviation, averages about 1.

```@example netcal
n_check = 300
inside = zeros(2)
squared_error = zeros(2)
for i in 1:n_check
    kept = abc(table_z[i, :]; skip = i)
    for j in 1:2
        lo, hi = quantile(kept[:, j], (0.05, 0.95))
        inside[j] += lo <= table_u[i, j] <= hi
        squared_error[j] += ((table_u[i, j] - mean(kept[:, j])) / std(kept[:, j]))^2
    end
end
println("Coverage of the 90% interval (θ, D): ", round.(inside ./ n_check, digits = 2))
println("Mean squared standardised error (θ, D): ",
    round.(squared_error ./ n_check, digits = 2))
```

A table of this size serves two parameters. With more parameters the share of rows near any dataset shrinks fast, and the table needs to grow, or the prior to be narrowed first by history matching.

## Why not a Gaussian synthetic likelihood

A synthetic likelihood simulates many datasets at each parameter value, fits a multivariate Gaussian to their summaries, and evaluates the data under it. It needs fresh simulations for every parameter value, and it is only as good as the Gaussian.

Here the Gaussian is a poor description of the summaries. Take the true parameters, simulate 300 datasets, and fit a Gaussian to them. If it were adequate, about 5% of the same simulated datasets would lie beyond its 95% contour.

```@example netcal
replicates = reduce(hcat,
    [summary_of(reported_counts(u_true, StableRNG(20_000 + i))) for i in 1:300])'
centre = vec(mean(replicates; dims = 1))
spread = cov(replicates) + 1e-6 * I
distance2 = [(r - centre)' * (spread \ (r - centre)) for r in eachrow(replicates)]
println("Share beyond the Gaussian's 95% contour: ",
    round(mean(distance2 .> quantile(Chisq(n_weeks), 0.95)), digits = 2))
```

Most of the noise is a random shift in outbreak timing, which moves the whole weekly curve earlier or later, and some outbreaks die out. A Gaussian on the weekly summaries cannot represent either. Among the replicates in which the outbreak took off, the week with the most cases varies.

```@example netcal
peak_week = [argmax(r) for r in eachrow(replicates) if maximum(r) > 3]
println("Peak week among outbreaks that took off: ",
    [count(==(w), peak_week) for w in 1:n_weeks])
```

ABC from a table makes no such assumption: it keeps whatever shape the simulated summaries have. That is the reason to prefer it here to a Gaussian synthetic likelihood.

## Choices to revisit

- **The summary.** Weekly log counts keep the timing, which carries most of the information about the parameters. A summary that discards the timing, such as the total number of cases, would be less noisy and also less informative.
- **The distance and the share kept.** Keeping fewer rows narrows the posterior towards the exact one but leaves fewer to describe it. The calibration check above is the way to choose.
- **The emulator.** The kernel's lengthscale was fixed, and the noise level was shared across the parameter space. A model with noise that varies with the parameters, or a longer wave sequence, suits a larger parameter space.
