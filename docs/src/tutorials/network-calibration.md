# Screening and fitting large network models

The [pairwise likelihood on a network](@ref "Fitting on a network") applies when infection times are observed. Often the data are something else, such as the number of cases reported each week, and no cheap likelihood covers them. On a large network the likelihood of such data is out of reach, but simulation is not. This page uses simulations in two ways, on one model and one set of weekly reported counts:

- History matching uses a small number of simulations to rule out the parts of parameter space that cannot produce the data, before any expensive work.
- ABC from a table of simulations gives a posterior from one table of prior simulations, which is reused for every dataset.

## The model and the data

The network is a random graph of 10,000 people with about six contacts each. Each outbreak starts from three cases, and each case is infectious for `D` days. The mean contact interval `θ` and the infectious period `D`, both in days, are the two parameters to infer. The prior is log-uniform on `θ` from 10 to 60 days and uniform on `D` from 3 to 14 days. The data are the cases reported in each of 12 weeks, each case reported with probability 0.3.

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

draw_prior(rng) = (θ = exp(rand(rng, Uniform(log(10), log(60)))), D = rand(rng, Uniform(3, 14)))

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

summary_of(counts) = log1p.(counts)

θ_true, D_true = 35.0, 8.0
z_obs = summary_of(reported_counts(θ_true, D_true, StableRNG(100)))
println("Reported cases: ", round.(Int, expm1.(z_obs)))
```

We use `θ_true` and `D_true` only to generate the data and to check the results against them.

## History matching

History matching fits a cheap statistical model, an *emulator*, to the output of a few simulations. It then asks, for each point in parameter space, whether the observed summary is plausible given what the emulator predicts there. A point where it is not, by a wide margin, is ruled out. It only rules out regions of parameter space.

First run the model at 160 points drawn from the prior, with a different seed for each.

```@example netcal
n_design = 160
design = [draw_prior(StableRNG(hash((:design_point, i)))) for i in 1:n_design]
runs = Matrix{Float64}(undef, n_design, n_weeks)
Threads.@threads for i in 1:n_design
    runs[i, :] = summary_of(reported_counts(design[i].θ, design[i].D,
        StableRNG(hash((:design, i)))))
end
```

The emulator for each week's summary is a Gaussian process, fitted with [AbstractGPs.jl](https://github.com/JuliaGaussianProcesses/AbstractGPs.jl). Its inputs are `log θ` and `D`, so one lengthscale per input is in units of log-days and days. For each week the lengthscales and the noise variance, which stands for the noise between simulations at one point, are chosen from a short grid by the marginal likelihood. A prediction returns a mean and a variance that includes that noise.

```@example netcal
using AbstractGPs

inputs(θ, D) = [log.(θ)'; D']
design_inputs = ColVecs(inputs(getfield.(design, :θ), getfield.(design, :D)))

function emulator(y)
    centre, scale = mean(y), var(y)
    gp_with(ℓθ, ℓD) = GP(scale * with_lengthscale(SEKernel(), 1.0) ∘ ARDTransform([1 / ℓθ, 1 / ℓD]))
    grid = [(ℓθ, ℓD, noise) for ℓθ in (0.5, 1.0, 2.0), ℓD in (3.0, 6.0, 12.0),
        noise in (0.01, 0.03, 0.1, 0.3) .* scale]
    best = argmax(g -> logpdf(gp_with(g[1], g[2])(design_inputs, g[3]), y .- centre), vec(grid))
    posterior_gp = posterior(gp_with(best[1], best[2])(design_inputs, best[3]), y .- centre)
    return points -> begin
        m, v = mean_and_var(posterior_gp(points, best[3]))
        return m .+ centre, v
    end
end

emulators = [emulator(runs[:, w]) for w in 1:n_weeks]
nothing # hide
```

The *implausibility* of a point is the largest, over weeks, of the distance between the observed summary and the emulator's mean, in units of the emulator's standard deviation. The emulator's variance already includes the noise between simulations at one point, the noise that separates the data from the mean. Points with an implausibility above 3 are ruled out.

```@example netcal
function implausibility(θ, D, z)
    points = ColVecs(inputs(θ, D))
    worst = zeros(length(θ))
    for w in eachindex(z)
        m, v = emulators[w](points)
        worst .= max.(worst, abs.(z[w] .- m) ./ sqrt.(v))
    end
    return worst
end

θ_axis = exp.(range(log(10), log(60); length = 60))
D_axis = range(3, 14; length = 60)
θ_grid = repeat(θ_axis, 1, length(D_axis))
D_grid = repeat(D_axis', length(θ_axis), 1)
implausible = reshape(implausibility(vec(θ_grid), vec(D_grid), z_obs), size(θ_grid))
println("Share of the prior not ruled out: ", round(mean(implausible .< 3), digits = 2))
println("Implausibility at the true parameters: ",
    round(only(implausibility([θ_true], [D_true], z_obs)), digits = 2))
```

```@example netcal
using CairoMakie

fig = Figure(size = (500, 400))
ax = Axis(fig[1, 1]; xlabel = "Mean contact interval θ (days)",
    ylabel = "Infectious period D (days)", xscale = log10)
hm = heatmap!(ax, θ_axis, D_axis, min.(implausible, 6); colormap = :viridis)
contour!(ax, θ_axis, D_axis, implausible; levels = [3.0], color = :white)
scatter!(ax, [θ_true], [D_true]; color = :red, marker = :x, markersize = 14)
Colorbar(fig[1, 2], hm; label = "Implausibility")
fig
```

The white line bounds the region that is not ruled out, and the cross marks the parameters that generated the data. History matching is usually run in waves: a second design is placed inside the remaining region and the emulators are refitted there.

A point is ruled out when the emulator says its output is far from the data. An emulator that is too confident rules out points it should not. To see how often that happens here, simulate data at random points from the prior and count how often the generating point is ruled out.

```@example netcal
wrongly_ruled_out = sum(1:40) do s
    p = draw_prior(StableRNG(hash((:point, s))))
    z = summary_of(reported_counts(p.θ, p.D, StableRNG(hash((:check, s)))))
    only(implausibility([p.θ], [p.D], z)) > 3
end
println("Generating point ruled out in ", wrongly_ruled_out, " of 40 datasets")
```

## ABC from a table of simulations

For a posterior, simulate once from the prior and keep the parameters with the summary of each run. This table does not depend on the data. We make it once and use it for every dataset.

```@example netcal
n_table = 5000
table_par = [draw_prior(StableRNG(hash((:table_point, i)))) for i in 1:n_table]
table_z = Matrix{Float64}(undef, n_table, n_weeks)
Threads.@threads for i in 1:n_table
    table_z[i, :] = summary_of(reported_counts(table_par[i].θ, table_par[i].D,
        StableRNG(hash((:table, i)))))
end
table_θ = getfield.(table_par, :θ)
table_D = getfield.(table_par, :D)
```

ABC by rejection then keeps the rows whose summary is closest to the data. Here the distance is Euclidean after scaling each week by its standard deviation across the table, and the closest 2% of rows are kept. The kept rows are a sample from the approximate posterior.

```@example netcal
week_sd = vec(std(table_z; dims = 1))

function abc(z; keep = 0.02, skip = 0)
    dist = [i == skip ? Inf : norm((table_z[i, :] .- z) ./ week_sd) for i in 1:n_table]
    return partialsortperm(dist, 1:round(Int, keep * n_table))
end

kept = abc(z_obs)
for (name, values, truth) in (("θ", table_θ, θ_true), ("D", table_D, D_true))
    lo, mid, hi = quantile(values[kept], (0.05, 0.5, 0.95))
    println(name, ": median ", round(mid, digits = 1), " days, 90% interval ",
        round(lo, digits = 1), " to ", round(hi, digits = 1), "; true ", truth)
end
```

```@example netcal
fig = Figure(size = (500, 400))
ax = Axis(fig[1, 1]; xlabel = "Mean contact interval θ (days)",
    ylabel = "Infectious period D (days)", xscale = log10)
scatter!(ax, table_θ, table_D; color = (:grey, 0.15), markersize = 4)
scatter!(ax, table_θ[kept], table_D[kept]; color = :steelblue, markersize = 5)
scatter!(ax, [θ_true], [D_true]; color = :red, marker = :x, markersize = 14)
fig
```

Because the table is reused, checking the method costs no new simulation. Treat each of the first 300 rows in turn as the data, leave it out of the table, and find the posterior. If the method is calibrated, the generating parameters fall inside the 90% interval in about 90% of datasets, and the squared distance from the posterior mean, in units of the posterior standard deviation, averages about 1.

```@example netcal
n_check = 300
inside = zeros(2)
squared_error = zeros(2)
for i in 1:n_check
    rows = abc(table_z[i, :]; skip = i)
    for (j, (values, truth)) in enumerate(((table_θ, table_θ[i]), (table_D, table_D[i])))
        lo, hi = quantile(values[rows], (0.05, 0.95))
        inside[j] += lo <= truth <= hi
        squared_error[j] += ((truth - mean(values[rows])) / std(values[rows]))^2
    end
end
println("Coverage of the 90% interval (θ, D): ", round.(inside ./ n_check, digits = 2))
println("Mean squared standardised error (θ, D): ",
    round.(squared_error ./ n_check, digits = 2))
```

With more parameters the table needs to grow, or the prior to be narrowed first by history matching.

## Choices to revisit

- The summary: weekly log counts keep the timing. The total number of cases would discard it.
- The distance and the share kept: the calibration check above is the way to choose.
- The emulator: its lengthscales and noise level are picked from a short grid, and the noise level is shared across the parameter space.
