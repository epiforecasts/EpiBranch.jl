# Screening and fitting a large network by history matching and ABC

On a large network no likelihood is cheap, but simulation is: its cost grows with the number of cases, and a run on a network of 10,000 people takes a few milliseconds. This page shows two ways to use that on weekly reported counts, and why a third does not work here. [History matching](https://doi.org/10.1016/j.jcp.2008.10.035) with Gaussian-process emulators rules out regions of parameter space after a few dozen simulations, before any expensive work. Approximate Bayesian computation (ABC) by rejection gives a posterior from one table of simulations, which is reused for every dataset. A Gaussian synthetic likelihood built on the emulators is the obvious alternative, and it is not calibrated for these data. [Neural posterior estimation on a large network](@ref) fits the same model with a neural network.

## The model and the data

The model is the one in the neural posterior estimation page: a random graph of 10,000 people with about six contacts each, three index cases, a mean contact interval `θ` and an infectious period `D`, both in days. The prior is log-uniform on `θ` from 10 to 60 days and uniform on `D` from 3 to 14 days. The data are the cases reported in each of 12 weeks, each case reported with probability 0.3. We work with `log(1 + count)`, and with parameters rescaled to the unit square, `u = (log θ, D)` mapped to `[0, 1]²`.

```@example netscreen
using EpiBranch
using Distributions
using Graphs
using Statistics
using StableRNGs
using LinearAlgebra
using CairoMakie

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

lower, upper = [log(10), 3.0], [log(60), 14.0]
natural(u) = lower .+ u .* (upper .- lower)

# n draws from the prior, in columns of the unit square, and the log counts simulated for each.
function simulate_table(U, tag)
    Z = Matrix{Float64}(undef, n_weeks, size(U, 2))
    Threads.@threads for i in axes(U, 2)
        θ, D = natural(U[:, i])
        Z[:, i] = log1p.(reported_counts(exp(θ), D, StableRNG(hash((tag, i)))))
    end
    return Z
end

z_obs = log1p.(reported_counts(35.0, 8.0, StableRNG(100)))
println("Reported cases: ", round.(Int, expm1.(z_obs)))
```

The values 35 and 8 only generate the data, and are used to check the results. The analysis treats the network, the reporting probability, the three index cases and the 12-week window as known.

## Screening by history matching

History matching asks which parameters could have produced the data, not which are most probable. We simulate at 60 parameter sets from the prior and fit one Gaussian-process emulator for each week's log count. The emulator is a squared-exponential kernel, with its length scale and the variance of the simulation noise chosen by grid search over the marginal likelihood. Its prediction at a new parameter set has a mean `μ`, a variance `v` for the emulator's own uncertainty, and the noise variance `ν` of a single simulation.

```@example netscreen
sqexp(A, B, ℓ) = [exp(-sum(abs2, (A[:, i] .- B[:, j]) ./ ℓ) / 2) for i in axes(A, 2), j in axes(B, 2)]

# Emulator of one output y over the unit square; returns a function giving μ, v and ν.
function fit_emulator(U, y)
    m, s = mean(y), std(y)
    ys = (y .- m) ./ s
    best = (ll = -Inf, ℓ = 0.0, ν = 0.0, F = nothing)
    for ℓ in (0.1, 0.2, 0.4, 0.8), ν in (0.01, 0.03, 0.1, 0.3, 1.0)
        F = cholesky(Symmetric(sqexp(U, U, ℓ) + ν * I))
        ll = -dot(ys, F \ ys) / 2 - sum(log, diag(F.L))
        best = ll > best.ll ? (ll = ll, ℓ = ℓ, ν = ν, F = F) : best
    end
    α = best.F \ ys
    return function (Unew)
        k = sqexp(U, Unew, best.ℓ)
        v = 1 .- vec(sum(abs2, best.F.L \ k; dims = 1))
        return m .+ s .* (k' * α), s^2 .* max.(v, 0), s^2 * best.ν
    end
end
nothing # hide
```

The implausibility of a parameter set is the largest, over the 12 weeks, of the distance between the observed value and the emulator mean, in units of the standard deviation of `v + ν`. A parameter set with implausibility above 3 is ruled out. The ones that remain are the "not ruled out yet" region. We evaluate on a grid over the unit square. A second wave puts 60 new simulations in what remains, which sharpens the emulators where it matters, and rules out more.

```@example netscreen
function implausibility(U, Z, candidates)
    imp = zeros(size(candidates, 2))
    for k in 1:n_weeks
        μ, v, ν = fit_emulator(U, Z[k, :])(candidates)
        imp .= max.(imp, abs.(z_obs[k] .- μ) ./ sqrt.(v .+ ν))
    end
    return imp
end

grid = range(0, 1; length = 60)
candidates = hcat(([a, b] for a in grid for b in grid)...)

U1 = rand(StableRNG(11), 2, 60)
Z1 = simulate_table(U1, :wave1)
remaining1 = candidates[:, implausibility(U1, Z1, candidates) .< 3]

U2 = remaining1[:, rand(StableRNG(12), axes(remaining1, 2), 60)]
Z2 = simulate_table(U2, :wave2)
remaining2 = remaining1[:, implausibility(hcat(U1, U2), hcat(Z1, Z2), remaining1) .< 3]

println("Share of the prior not ruled out: ",
    round(size(remaining1, 2) / size(candidates, 2), digits = 2), " after wave 1, ",
    round(size(remaining2, 2) / size(candidates, 2), digits = 2), " after wave 2 (120 simulations)")
```

In a run of this page, wave 1 rules out about 80% of the prior and wave 2 a little more, with 120 simulations in all. Screening bounds where the answer can be. It does not give a posterior, and the region left is wider than the posterior below. Its use is to cut the range before simulations that cost more, such as larger networks or many replicates.

## Approximate Bayesian computation from a table of simulations

A posterior needs more simulations, but they need not depend on the data. We simulate once from the whole prior, 10,000 parameter sets, and keep a table of parameters and weekly counts. For any dataset, ABC by rejection keeps the 100 parameter sets whose simulated counts are closest to it, which is a 1% acceptance, and their parameters are the posterior sample. The distance is the Euclidean distance between the 12 log counts, each in units of its standard deviation across the table.

```@example netscreen
U_table = rand(StableRNG(21), 2, 10_000)
Z_table = simulate_table(U_table, :table)
weekly_sd = vec(std(Z_table; dims = 2))

# The parameter sets (unit square) of the k simulations nearest to z; `skip` leaves one table row out.
function abc(z; k = 100, skip = 0)
    d = [sum(abs2, (Z_table[:, i] .- z) ./ weekly_sd) for i in axes(Z_table, 2)]
    skip > 0 && (d[skip] = Inf)
    return U_table[:, partialsortperm(d, 1:k)]
end

posterior = abc(z_obs)
println("Posterior mean of log θ and D: ", round.(vec(mean(reduce(hcat, natural(posterior[:, i]) for i in axes(posterior, 2)); dims = 2)), digits = 2),
    " (the data came from log 35 = ", round(log(35), digits = 2), " and 8)")
```

Because the table does not depend on the data, the same table checks calibration at no further cost. For each of the first 300 rows we treat its counts as the data, leave that row out, run ABC and check whether its parameters fall inside the 90% interval. If the posterior is calibrated, this happens 90% of the time. The posterior standard deviation relative to that of the prior shows how much the data narrow each parameter.

```@example netscreen
prior_sd = 1 / sqrt(12)   # of each parameter on the unit square

function abc_calibration(n_test)
    inside = zeros(2)
    narrowing = zeros(2)
    for j in 1:n_test
        post = abc(Z_table[:, j]; skip = j)
        for p in 1:2
            inside[p] += quantile(post[p, :], 0.05) <= U_table[p, j] <= quantile(post[p, :], 0.95)
            narrowing[p] += std(post[p, :]) / prior_sd
        end
    end
    return (coverage = inside ./ n_test, sd_ratio = narrowing ./ n_test)
end

c = abc_calibration(300)
println("Coverage of the 90% interval for log θ and D: ", round.(c.coverage, digits = 2),
    "; posterior sd / prior sd: ", round.(c.sd_ratio, digits = 2))
```

With 300 test datasets the Monte Carlo error of a coverage near 0.9 is about 0.02. In a run of this page the coverage was 0.90 and 0.91, and the posterior standard deviation was about 0.35 of the prior's for `log θ` and 0.77 for `D`. The acceptance rate and the distance are choices to revisit: a lower acceptance rate narrows the posterior and needs a larger table.

## Why not a Gaussian synthetic likelihood

A synthetic likelihood replaces the unknown distribution of the data at a parameter set by a Gaussian, with a mean and a variance estimated from simulations. The emulators above give that directly: for each week, a Gaussian with mean `μ` and variance `v + ν`, multiplied across weeks. We fit the emulators on the first 300 rows of the table and compute the posterior on a grid, for 300 other rows, and check its coverage in the same way.

```@example netscreen
fine = hcat(([a, b] for a in range(0, 1; length = 40) for b in range(0, 1; length = 40))...)
emulated = [fit_emulator(U_table[:, 1:300], Z_table[k, 1:300])(fine) for k in 1:n_weeks]

function synthetic_posterior(z)
    loglik = sum(-((z[k] .- μ) .^ 2 ./ (v .+ ν) .+ log.(v .+ ν)) ./ 2
                 for (k, (μ, v, ν)) in enumerate(emulated))
    w = exp.(loglik .- maximum(loglik))
    return w ./ sum(w)
end

# The q-quantile of a weighted sample.
function weighted_quantile(x, w, q)
    order = sortperm(x)
    return x[order][findfirst(>=(q), cumsum(w[order]))]
end

inside = zeros(2)
for j in 301:600
    w = synthetic_posterior(Z_table[:, j])
    for p in 1:2
        inside[p] += weighted_quantile(fine[p, :], w, 0.05) <= U_table[p, j] <=
                     weighted_quantile(fine[p, :], w, 0.95)
    end
end
println("Synthetic likelihood: coverage of the 90% interval for log θ and D: ", round.(inside ./ 300, digits = 2))
```

In a run of this page the coverage was 0.67 and 0.72, well below 0.9, so the intervals are too narrow, where ABC from the table was calibrated. Most of the noise in the weekly counts is a random shift in the timing of the outbreak, which moves all weeks together. A Gaussian for each week with independent noise cannot represent that. Rejection from a table of simulations makes no such assumption, and costs only the table.

## The posterior for the data

```@example netscreen
fig = Figure(size = (800, 320))
ax1 = Axis(fig[1, 1]; xlabel = "θ (days)", ylabel = "D (days)", title = "Not ruled out")
for (region, colour) in [(remaining1, :lightgrey), (remaining2, :grey)]
    pts = reduce(hcat, natural(region[:, i]) for i in axes(region, 2))
    scatter!(ax1, exp.(pts[1, :]), pts[2, :]; color = colour, markersize = 4)
end
ax2 = Axis(fig[1, 2]; xlabel = "θ (days)", ylabel = "D (days)", title = "ABC posterior")
pts = reduce(hcat, natural(posterior[:, i]) for i in axes(posterior, 2))
scatter!(ax2, exp.(pts[1, :]), pts[2, :]; markersize = 6)
for ax in (ax1, ax2)
    xlims!(ax, 10, 60)
    ylims!(ax, 3, 14)
    scatter!(ax, [35.0], [8.0]; color = :red, marker = :cross, markersize = 14)
end
fig
```

The red cross marks the values that generated the data. In the left panel the light grey region is what remains after wave 1 and the dark grey region after wave 2. A single dataset cannot show calibration. The checks above do that.

## Choices to revisit

- The summary: ABC compares all 12 weekly counts. A lower-dimensional summary needs a smaller table, at the price of discarding information.
- The emulators: a squared-exponential kernel on a few dozen points suits two parameters. With more parameters the number of design points and the choice of kernel matter more.
- The implausibility cut-off: 3 is the usual choice and errs on the side of keeping parameter sets.
- Model discrepancy: the data here come from the model. Real data would not, and none of the checks says anything about a misspecified model.
