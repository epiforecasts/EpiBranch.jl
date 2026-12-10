# Screening and fitting large network models

The [pairwise likelihood on a network](@ref "Fitting on a network") applies when infection times are observed. Often the data are something else, such as the number of cases reported each week, with no cheap likelihood. On a large network the likelihood of such data is intractable, but simulation is feasible. This page uses simulations in two ways, on one model and one set of weekly reported counts, and then combines them:

- History matching uses a small number of simulations to rule out the parts of parameter space that cannot produce the data ([Vernon et al., 2010](https://doi.org/10.1214/10-BA524)), in two waves.
- ABC from a table of simulations gives a posterior from one table of prior simulations, which is reused for every dataset and for the checks of the method.
- The two are joined by drawing the table from the prior restricted to the region that history matching did not rule out ([McKinley et al., 2018](https://doi.org/10.1214/17-STS618)).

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
draw_points(n, tag) = [draw_prior(StableRNG(hash((tag, i)))) for i in 1:n]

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

# Runs `reps` simulations at each point: an array of points × runs × weeks.
function simulate_runs(points, reps, tag)
    out = Array{Float64}(undef, length(points), reps, n_weeks)
    Threads.@threads for idx in collect(CartesianIndices((length(points), reps)))
        i, r = Tuple(idx)
        out[i, r, :] = summary_of(reported_counts(points[i].θ, points[i].D,
            StableRNG(hash((tag, i, r)))))
    end
    return out
end

θ_true, D_true = 35.0, 8.0
z_obs = summary_of(reported_counts(θ_true, D_true, StableRNG(100)))
println("Reported cases: ", round.(Int, expm1.(z_obs)))
```

We use `θ_true` and `D_true` only to generate the data and to check the results against them.

The analysis treats four things as known: the network, which is the same graph for the data and for every simulation, the reporting probability, the three index cases and the 12-week window. With real data each of them would need to be checked, or given its own parameter. It also treats the model as exact. On real data the implausibility below needs a model discrepancy term for the difference between the model and the system it represents ([Kennedy and O'Hagan, 2001](https://doi.org/10.1111/1467-9868.00294); equation 8 of [Andrianakis et al., 2015](https://doi.org/10.1371/journal.pcbi.1003968)). Here the discrepancy is zero only because the data come from the model, and the `discrepancy` argument below is the place to set it.

## History matching

History matching fits a cheap statistical model, an *emulator*, to the output of a few simulations. It then asks, for each point in parameter space, whether the observed summary is plausible given what the emulator predicts there. A point where it is not, by a wide margin, is ruled out. It only rules out regions of parameter space.

### Variability between runs

The model is stochastic, so the emulator has to represent the variability between runs at one point as well as the mean. With three index cases and a reproduction number near 1.2 at the generating values, many outbreaks die out early. The figure shows 300 runs at the generating values, and at a point where outbreaks almost always take off.

```@example netcal
using CairoMakie

at_true = simulate_runs(fill((θ = θ_true, D = D_true), 300), 1, :spread_true)[:, 1, :]
at_fast = simulate_runs(fill((θ = 15.0, D = 10.0), 300), 1, :spread_fast)[:, 1, :]
total_reported(z) = round.(Int, vec(sum(expm1.(z); dims = 2)))

fig = Figure(size = (700, 300))
for (col, (label, z)) in enumerate((("θ = 35, D = 8", at_true), ("θ = 15, D = 10", at_fast)))
    ax = Axis(fig[1, col]; title = label, xlabel = "Cases reported in 12 weeks",
        ylabel = "Runs")
    hist!(ax, total_reported(z); bins = 30)
end
fig
```

```@example netcal
for (label, z) in (("θ = 35, D = 8", at_true), ("θ = 15, D = 10", at_fast))
    total = total_reported(z)
    println(label, ": quartiles of the total ", quantile(total, [0.25, 0.5, 0.75]),
        "; share of runs with fewer than 5 reported cases: ", round(mean(total .< 5), digits = 2))
end
```

At the generating values the distribution has two parts, runs that die out and runs that take off, and its spread is much larger than at the second point. Two things follow. The variability between runs is far from constant across parameter space, and a cut-off based on standard deviations assumes a better-behaved distribution than this one. Both come back below.

### Wave 1

Wave 1 runs the model four times at each of 40 points drawn from the prior, 160 runs as before, and holds back 20 further runs at new points to test the emulators.

```@example netcal
using AbstractGPs

inputs(θ, D) = ColVecs([log.(θ)'; D'])

n_points, n_reps = 40, 4
wave1_points = draw_points(n_points, :wave1_point)
wave1_runs = simulate_runs(wave1_points, n_reps, :wave1)

n_holdout = 20
holdout_points = draw_points(n_holdout, :holdout_point)
holdout_runs = simulate_runs(holdout_points, 1, :holdout)[:, 1, :]
nothing # hide
```

Following [Andrianakis et al. (2015)](https://doi.org/10.1371/journal.pcbi.1003968), each week's emulator is a Gaussian process for the mean of the runs at a point, fitted with [AbstractGPs.jl](https://github.com/JuliaGaussianProcesses/AbstractGPs.jl). The variability between runs is estimated from the replicates: for each week, the 90th percentile over design points of the variance between the four runs at a point. It is used as a constant *ensemble variance*, which is conservative where runs vary little and may be too small where they vary most. The Gaussian process for the mean has noise variance equal to the ensemble variance over the number of runs. A noise level that varies with the inputs ([Binois et al., 2018](https://doi.org/10.1080/10618600.2018.1458625)) would follow the variability more closely. The inputs are `log θ` and `D`, so one lengthscale per input is in units of log-days and days, and the lengthscales are chosen from a short grid by the marginal likelihood.

```@example netcal
function fit_wave(points, runs)
    x = inputs(getfield.(points, :θ), getfield.(points, :D))
    reps = size(runs, 2)
    means = dropdims(mean(runs; dims = 2); dims = 2)
    variances = dropdims(var(runs; dims = 2); dims = 2)
    ensemble_var = [quantile(variances[:, w], 0.9) for w in 1:n_weeks]
    emulators = map(1:n_weeks) do w
        y = means[:, w]
        centre, scale = mean(y), var(y)
        noise = ensemble_var[w] / reps
        gp_with(ℓθ, ℓD) = GP(scale * with_lengthscale(SEKernel(), 1.0) ∘ ARDTransform([1 / ℓθ, 1 / ℓD]))
        grid = [(ℓθ, ℓD) for ℓθ in (0.4, 0.8, 1.6, 3.2), ℓD in (2.0, 4.0, 8.0, 16.0)]
        best = argmax(g -> logpdf(gp_with(g...)(x, noise), y .- centre), vec(grid))
        fitted = posterior(gp_with(best...)(x, noise), y .- centre)
        return points -> begin
            m, v = mean_and_var(fitted(points))
            return m .+ centre, v
        end
    end
    return (; emulators, ensemble_var)
end

wave1 = fit_wave(wave1_points, wave1_runs)
nothing # hide
```

The held-back runs test the emulators. For each, the standardised error is the distance from the emulator's mean, in units of the standard deviation made up of the emulator's variance and the ensemble variance. If the emulators are adequate these are mostly within ±2 and almost never beyond ±3. Errors that are too large mean the emulators are overconfident, and errors that are too small mean they are conservative.

```@example netcal
function standardised_errors(wave, θ, D, Z; discrepancy = 0.0)
    points = inputs(θ, D)
    errors = Matrix{Float64}(undef, length(θ), n_weeks)
    for w in 1:n_weeks
        m, v = wave.emulators[w](points)
        errors[:, w] = (Z[:, w] .- m) ./ sqrt.(v .+ wave.ensemble_var[w] .+ discrepancy)
    end
    return errors
end

function describe_errors(errors)
    println("Standardised errors: mean ", round(mean(errors), digits = 2),
        ", sd ", round(std(errors), digits = 2),
        "; beyond ±2: ", round(mean(abs.(errors) .> 2), digits = 3),
        ", beyond ±3: ", round(mean(abs.(errors) .> 3), digits = 3))
end

holdout_errors = standardised_errors(wave1, getfield.(holdout_points, :θ),
    getfield.(holdout_points, :D), holdout_runs)
describe_errors(holdout_errors)
```

The *implausibility* of a point is the distance between the observed summary and the emulator's mean, in the same units, for one week. The page combines the weeks by taking the second highest in wave 1. [Vernon et al. (2010, p. 635)](https://doi.org/10.1214/10-BA524) do this in the first wave because the maximum is sensitive to a single poor emulator, and say that the cut-off should be 3 or more depending on how correlated the outputs are. Points with an implausibility above 3 are ruled out. The cut-off of 3 rests on the three sigma rule ([Pukelsheim, 1994](https://doi.org/10.1080/00031305.1994.10476030)), which needs a continuous unimodal distribution. The runs above are not unimodal at the generating values, so the rule does not guarantee anything here. We check the cut-off by simulation instead.

```@example netcal
function implausibility(wave, θ, D, Z; rank = 1, discrepancy = 0.0)
    errors = abs.(standardised_errors(wave, θ, D, Z; discrepancy))
    return [sort(row; rev = true)[rank] for row in eachrow(errors)]
end

observed = reshape(z_obs, 1, :)
in_wave1(θ, D) = implausibility(wave1, θ, D, observed; rank = 2) .< 3

θ_axis = exp.(range(log(10), log(60); length = 60))
D_axis = range(3, 14; length = 60)
θ_grid = repeat(θ_axis, 1, length(D_axis))
D_grid = repeat(D_axis', length(θ_axis), 1)
implausible1 = reshape(implausibility(wave1, vec(θ_grid), vec(D_grid), observed; rank = 2),
    size(θ_grid))
println("Share of the prior not ruled out after wave 1: ", round(mean(implausible1 .< 3), digits = 2))
println("Implausibility at the true parameters: ",
    round(only(implausibility(wave1, [θ_true], [D_true], observed; rank = 2)), digits = 2))
```

A point is ruled out when the emulator says its output is far from the data, and an emulator that is too confident rules out points it should not. To see how often that happens here, simulate data at 200 random points from the prior and count how often the generating point is ruled out. With 200 datasets the 95% interval for the rate is narrow enough to be useful, which 40 datasets would not give. The interval is a Wilson score interval. The check is run for the second highest implausibility and for the maximum.

```@example netcal
n_checks = 200
check_points = draw_points(n_checks, :check_point)
check_runs = simulate_runs(check_points, 1, :check)[:, 1, :]
check_θ, check_D = getfield.(check_points, :θ), getfield.(check_points, :D)

function wilson(k, n; z = 1.96)
    p = k / n
    centre = (p + z^2 / (2n)) / (1 + z^2 / n)
    half = z * sqrt(p * (1 - p) / n + z^2 / (4n^2)) / (1 + z^2 / n)
    return (centre - half, centre + half)
end

for (label, rank) in (("second highest", 2), ("highest", 1))
    ruled_out = sum(implausibility(wave1, check_θ, check_D, check_runs; rank) .> 3)
    lo, hi = wilson(ruled_out, n_checks)
    println("Generating point ruled out with the ", label, " implausibility in ", ruled_out,
        " of ", n_checks, " datasets (95% interval ", round(100lo, digits = 1), "% to ",
        round(100hi, digits = 1), "%)")
end
```

### Wave 2

History matching is run in waves. Wave 2 draws a new design from the prior restricted to the region that wave 1 did not rule out, runs the model four times at each of 40 points, holds back 20 runs, and refits the emulators on the smaller region. A point is not ruled out by wave 2 if it is also not ruled out by wave 1. From wave 2 on, the implausibility is the maximum over weeks: the aim of the wave is to tighten the region, so a single week that disagrees with the data is enough to rule a point out.

```@example netcal
function draw_in_region(n, tag, inside)
    drawn = []
    batch = 0
    while length(drawn) < n
        candidates = [draw_prior(StableRNG(hash((tag, batch, i)))) for i in 1:2000]
        keep = inside(getfield.(candidates, :θ), getfield.(candidates, :D))
        append!(drawn, candidates[keep])
        batch += 1
    end
    return identity.(drawn[1:n])
end

wave2_points = draw_in_region(n_points, :wave2_point, in_wave1)
wave2_runs = simulate_runs(wave2_points, n_reps, :wave2)
wave2 = fit_wave(wave2_points, wave2_runs)

holdout2_points = draw_in_region(n_holdout, :holdout2_point, in_wave1)
holdout2_runs = simulate_runs(holdout2_points, 1, :holdout2)[:, 1, :]
holdout2_errors = standardised_errors(wave2, getfield.(holdout2_points, :θ),
    getfield.(holdout2_points, :D), holdout2_runs)
describe_errors(holdout2_errors)
```

```@example netcal
in_wave2(θ, D) = in_wave1(θ, D) .& (implausibility(wave2, θ, D, observed) .< 3)

implausible2 = reshape(implausibility(wave2, vec(θ_grid), vec(D_grid), observed), size(θ_grid))
implausible2[implausible1 .>= 3] .= NaN
println("Share of the prior not ruled out after wave 2: ",
    round(mean(in_wave2(vec(θ_grid), vec(D_grid))), digits = 2))
println("Implausibility at the true parameters in wave 2: ",
    round(only(implausibility(wave2, [θ_true], [D_true], observed)), digits = 2))
```

The held-back errors say how far to trust the second wave. The emulators are fitted only in the smaller region, which includes the points near the threshold where the runs are most variable, so they can be less well calibrated than in wave 1. The check of the region against ABC from the full prior below does not rely on them.

```@example netcal
fig = Figure(size = (900, 400))
for (col, (title, map, points)) in enumerate((("Wave 1", implausible1, wave1_points),
    ("Wave 2", implausible2, wave2_points)))
    ax = Axis(fig[1, col]; title, xlabel = "Mean contact interval θ (days)",
        ylabel = "Infectious period D (days)", xscale = log10)
    hm = heatmap!(ax, θ_axis, D_axis, min.(map, 6); colormap = :viridis, colorrange = (0, 6))
    contour!(ax, θ_axis, D_axis, implausible1; levels = [3.0], color = :white)
    contour!(ax, θ_axis, D_axis, ifelse.(isnan.(map), 10.0, map); levels = [3.0], color = :white,
        linestyle = :dash)
    scatter!(ax, getfield.(points, :θ), getfield.(points, :D); color = :black, markersize = 4)
    scatter!(ax, [θ_true], [D_true]; color = :red, marker = :x, markersize = 14)
    col == 2 && Colorbar(fig[1, 3], hm; label = "Implausibility")
end
fig
```

The white line bounds the region that wave 1 did not rule out and the dashed line the region left after wave 2. The cross marks the parameters that generated the data and the black dots the design points. The wave 2 check of the generating point is not repeated over many datasets, because each dataset would need its own second wave. Only the wave 1 check above is.

## ABC from a table of simulations

For a posterior, simulate once from the prior and keep the parameters with the summary of each run. This table does not depend on the data. We make it once and use it for every dataset.

```@example netcal
make_table(points, tag) = (θ = getfield.(points, :θ), D = getfield.(points, :D),
    z = simulate_runs(points, 1, tag)[:, 1, :])

logistic(x) = 1 / (1 + exp(-x))
logit(p) = log(p / (1 - p))
# Adjusted values are kept inside the prior's bounds by working on an unbounded scale.
to_free(θ, D) = [logit.((log.(θ) .- log(10)) ./ log(6)) logit.((D .- 3) ./ 11)]
from_free(u) = (θ = exp.(log(10) .+ log(6) .* logistic.(u[:, 1])),
    D = 3 .+ 11 .* logistic.(u[:, 2]))

function with_scale(table)
    return (; table..., free = to_free(table.θ, table.D), sd = vec(std(table.z; dims = 1)))
end

full = with_scale(make_table(draw_points(5000, :table_point), :table))
nothing # hide
```

ABC by rejection ([Pritchard et al., 1999](https://doi.org/10.1093/oxfordjournals.molbev.a026091)) keeps the rows whose summary is closest to the data. Here the distance is Euclidean after scaling each week by its standard deviation across the table. The kept rows are a sample from the approximate posterior. Two choices are left: how many rows to keep and whether to adjust them.

With 12 summaries for 2 parameters, rejection needs many rows to be accurate. [Biau et al.](https://arxiv.org/abs/1207.6461) show (their Corollary 4.1) that the error falls as `N^(-4/(m+p+4))` for `m` summaries and `p` parameters, and suggest keeping about `N^((p+4)/(m+p+4))` rows. For 5,000 rows that is about 17. [Beaumont et al. (2002)](https://doi.org/10.1093/genetics/162.4.2025) note that at practical tolerances rejection pulls the posterior towards the prior. Their local-linear regression adjustment weights the kept rows with an Epanechnikov kernel and moves each along the regression of the parameters on the differences in summaries, which allows more summaries to be used. The parameters are regressed on an unbounded scale so that adjusted values stay within the prior.

```@example netcal
distances(table, z) = vec(sqrt.(sum(abs2, (table.z .- z') ./ table.sd'; dims = 2)))

function abc(table, z; keep, adjust = false, skip = 0)
    dist = distances(table, z)
    skip > 0 && (dist[skip] = Inf)
    rows = partialsortperm(dist, 1:keep)
    weights = adjust ? 1 .- (dist[rows] ./ dist[rows[end]]) .^ 2 : ones(keep)
    free = table.free[rows, :]
    if adjust
        offsets = table.z[rows, :] .- z'
        design = [ones(keep) offsets]
        coef = (sqrt.(weights) .* design) \ (sqrt.(weights) .* free)
        free = free .- offsets * coef[2:end, :]
    end
    return (; from_free(free)..., weights)
end

function wquantile(x, w, p)
    order = sortperm(x)
    cumulative = cumsum(w[order]) ./ sum(w)
    return x[order][searchsortedfirst(cumulative, p)]
end
wmean(x, w) = sum(w .* x) / sum(w)
wsd(x, w) = sqrt(wmean((x .- wmean(x, w)) .^ 2, w))

function summarise(post)
    for (name, values, truth) in (("θ", post.θ, θ_true), ("D", post.D, D_true))
        lo, mid, hi = (wquantile(values, post.weights, p) for p in (0.05, 0.5, 0.95))
        println(name, ": median ", round(mid, digits = 1), " days, 90% interval ",
            round(lo, digits = 1), " to ", round(hi, digits = 1), "; true ", truth)
    end
end
nothing # hide
```

### Checking the method

Because the table is reused, checking the method costs no new simulation. Treat a row of the table as the data, leave it out, and find its posterior. [Prangle et al.](https://arxiv.org/abs/1301.3166) show (their Result 2) that if the test data are drawn from the prior used by the method, the coverage of the posterior intervals is right whatever the method does, even for the prior itself. A check that draws its test rows from the prior therefore cannot tell a posterior from the prior, and keeping every row would pass it.

The check here uses the 300 test rows whose summaries are closest to the observed data. This is the truncated prior of Prangle et al., and the calibration of a posterior holds for data in any set chosen from the summaries, so a correct method still covers. The prior no longer does, because these rows have parameters in a narrower range than the prior. The coverage of the 90% interval is reported with its Monte Carlo error, treating the test rows as independent, which they are not quite because they share the table. Alongside it are how much the posterior narrows, as the median ratio of its standard deviation to the prior's, and the root mean squared error of the posterior mean as a ratio to that of the prior mean. The first row gives the prior's own values, for the same test rows.

```@example netcal
using DataFrames

function calibration(table, z_obs; n_test = 300, keeps = (17, 50, 100, 250, 500))
    tests = partialsortperm(distances(table, z_obs), 1:n_test)
    truth = (table.θ[tests], table.D[tests])
    values = (table.θ, table.D)
    prior_mean, prior_sd = mean.(values), std.(values)
    prior_interval = [quantile(v, (0.05, 0.95)) for v in values]
    rmse(errors) = sqrt(mean(abs2, errors))
    prior_rmse = [rmse(truth[j] .- prior_mean[j]) for j in 1:2]
    row(label, adjusted, cover, sd, err) = (keep = label, adjusted = adjusted,
        cover_θ = round(cover[1], digits = 2), cover_D = round(cover[2], digits = 2),
        sd_θ = round(sd[1], digits = 2), sd_D = round(sd[2], digits = 2),
        rmse_θ = round(err[1], digits = 2), rmse_D = round(err[2], digits = 2))
    rows = [row("prior", "",
        [mean(prior_interval[j][1] .<= truth[j] .<= prior_interval[j][2]) for j in 1:2],
        [1.0, 1.0], [1.0, 1.0])]
    for keep in keeps, adjust in (false, true)
        hit, sds, errs = zeros(2), zeros(n_test, 2), zeros(n_test, 2)
        for (a, i) in enumerate(tests)
            post = abc(table, table.z[i, :]; keep, adjust, skip = i)
            for (j, v) in enumerate((post.θ, post.D))
                lo, hi = wquantile(v, post.weights, 0.05), wquantile(v, post.weights, 0.95)
                hit[j] += lo <= truth[j][a] <= hi
                sds[a, j] = wsd(v, post.weights) / prior_sd[j]
                errs[a, j] = truth[j][a] - wmean(v, post.weights)
            end
        end
        push!(rows, row(string(keep), adjust ? "yes" : "no", hit ./ n_test,
            [median(sds[:, 1]), median(sds[:, 2])],
            [rmse(errs[:, j]) / prior_rmse[j] for j in 1:2]))
    end
    return DataFrame(rows)
end

println("Monte Carlo error of a coverage near 0.9 with 300 test rows: ",
    round(sqrt(0.9 * 0.1 / 300), digits = 3))
check_full = calibration(full, z_obs)
```

A good choice keeps coverage close to 0.9, within about two Monte Carlo errors, and narrows the posterior as much as it can. The prior's own coverage is no better than that of the methods, so coverage alone cannot choose between them. The narrowing and the error of the posterior mean can: both rejection and adjustment give a smaller error than the prior mean. With the adjustment, very few rows leave too little for a regression on 12 summaries and the coverage collapses. The adjusted coverage rises towards 0.9 as more rows are kept, and the narrowing changes little between 250 and 500 rows. We keep 250 rows, 5% of the table.

```@example netcal
n_keep = 250
rejected = abc(full, z_obs; keep = n_keep)
adjusted = abc(full, z_obs; keep = n_keep, adjust = true)
println("Rejection:")
summarise(rejected)
println("With regression adjustment:")
summarise(adjusted)
```

```@example netcal
fig = Figure(size = (900, 400))
for (col, (title, post)) in enumerate((("Rejection", rejected), ("Regression adjustment", adjusted)))
    ax = Axis(fig[1, col]; title, xlabel = "Mean contact interval θ (days)",
        ylabel = "Infectious period D (days)", xscale = log10,
        limits = (nothing, nothing, 3, 14))
    scatter!(ax, full.θ, full.D; color = (:grey, 0.15), markersize = 4)
    scatter!(ax, post.θ, post.D; color = (:steelblue, 0.5), markersize = 5)
    scatter!(ax, [θ_true], [D_true]; color = :red, marker = :x, markersize = 14)
end
fig
```

The grey points are the table, the blue points the kept rows before and after the adjustment, and the cross the generating parameters.

## Joining the two

History matching can narrow the prior before ABC. Draw a second table from the prior restricted to the region that history matching did not rule out, and run ABC on it. The restricted prior puts all of the table's rows where the posterior can be, so the same number of simulations gives a denser table there. The check is run on the new table in the same way.

```@example netcal
restricted = with_scale(make_table(draw_in_region(5000, :restricted_point, in_wave2), :restricted))
check_restricted = calibration(restricted, z_obs)
```

The check of the new table is against its own, narrower prior, so the narrowing in the table is smaller than before.

The step assumes that the region ruled out holds negligible posterior mass ([Wilkinson, 2014](https://arxiv.org/abs/1401.1436)), and [McKinley et al. (2018)](https://doi.org/10.1214/17-STS618) show that history matching and ABC can settle on different parts of parameter space. The assumption can be checked, here against the ABC posterior from the full prior: the weight of that posterior outside the region not ruled out, and the two posteriors side by side.

```@example netcal
restricted_post = abc(restricted, z_obs; keep = n_keep, adjust = true)
println("Full prior, with regression adjustment:")
summarise(adjusted)
println("Restricted prior, with regression adjustment:")
summarise(restricted_post)
outside = 1 - wmean(in_wave2(adjusted.θ, adjusted.D), adjusted.weights)
println("Weight of the full-prior posterior outside the region not ruled out: ",
    round(outside, digits = 3))
```

If that weight is not negligible, the region lost mass that belongs to the posterior and the restricted posterior is too narrow. In that case the full-prior table is the safer posterior, and the second wave of history matching needs more care, for instance a wider cut-off.

## Choices to revisit

- The summary: weekly log counts keep the timing. The total number of cases would discard it.
- The distance and the share kept: the check above chooses among a few values, and with a different table or data the choice may differ.
- The emulator: a constant ensemble variance, from the 90th percentile of the per-point variances, is conservative where runs vary little. A noise level that varies with the inputs ([Binois et al., 2018](https://doi.org/10.1080/10618600.2018.1458625)) would follow the variability more closely.
- The cut-off: the three sigma rule does not hold for bimodal runs, so the cut-off is only as good as the simulation check of the first wave.
- Model discrepancy: zero here because the data come from the model, and not zero for real data.
