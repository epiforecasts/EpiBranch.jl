# Compiled library

The closed-form functions can be compiled into a standalone executable or shared library with [JuliaC.jl](https://github.com/JuliaLang/JuliaC.jl), which needs Julia 1.12 or later. The result needs no Julia installation and can be called from C, R or Python.

`trim/entry.jl` in the repository defines the C-callable functions. Scalars are `double`, and counts and family codes are `int`. A function that returns one number gives `NaN` where the Julia function throws. A function that returns several numbers writes them to a buffer the caller provides and returns 0, or -1 with the buffer set to `NaN`.

Offspring laws and delays are chosen by an integer code, because a C caller has no distribution objects.

| Offspring code | Law | `p1`, `p2` |
|---|---|---|
| 0 | Poisson | mean, unused |
| 1 | negative binomial | mean `R`, dispersion `k` |
| 2 | Poisson-lognormal | `μ`, `σ` of the log rate |
| 3 | Poisson-Weibull | shape, scale |
| 4 | Poisson with a gamma-distributed rate per chain (chain sizes only) | gamma shape, mean |

| Delay code | Distribution | `d1`, `d2` |
|---|---|---|
| 0 | exponential | mean, unused |
| 1 | gamma | shape, scale |
| 2 | lognormal | `μ`, `σ` |
| 3 | Weibull | shape, scale |

The functions, with `k = Inf` giving Poisson offspring where a dispersion is taken:

- `extinction_probability(R, k)`, `epidemic_probability(R, k)`
- `probability_contain(R, k, ind_control, pop_control)`
- `emergence_probability(R_wild, R_adapted, mutation_probability, k)`
- `proportion_transmission(R, k, prop_cases)`, `proportion_cases_individual(R, k, prop_transmission)`, `proportion_cases_offspring(R, k, prop_transmission)`
- `proportion_cluster_size(R, k, cluster_size)`
- `heterogeneous_contact_R(mean_contacts, sd_contacts, duration, prob_transmission, out)`, which writes `R` and `R_net` to `out[0:1]`
- `end_of_outbreak_probability(R, k, delay_code, d1, d2, tau)`
- `household_final_size(size, delay_code, d1, d2, window, n_initial, out)`, which writes the probabilities of final sizes `n_initial` to `size` to `out`, for a fixed infectious window
- `reproduction_number(offspring_code, p1, p2)`
- `reproduction_number_multi_type(M, n, k)` and `extinction_probability_multi_type(M, n, k, out)`, where `M` is the `n` by `n` next-generation matrix stored column by column
- `chain_size_logpdf(offspring_code, p1, p2, size)`
- `chain_size_loglik(offspring_code, p1, p2, sizes, n)`, the log-likelihood of `n` chain sizes read from a pointer
- `chain_length_loglik(offspring_code, p1, p2, lengths, n, n_initial)`, for offspring codes 0 and 1

`household_final_size` leaves out the extended-precision fallback that the Julia function uses for large households with weak transmission. Such a household gives `NaN`, as `juliac --trim` cannot compile that fallback.

To build the shared library, use a project that has EpiBranch, Distributions and JuliaC installed:

```julia
using JuliaC
image = ImageRecipe(;
    output_type = "--output-lib", file = "trim/entry.jl", trim_mode = "safe",
    add_ccallables = true
)
link = LinkRecipe(; image_recipe = image, outname = "libepibranch")
compile_products(image)
link_products(link)
```

The library starts the Julia runtime on its first call, so the C program only declares the functions and links against it:

```c
double extinction_probability(double R, double k);
int extinction_probability_multi_type(const double *M, int n, double k, double *out);
```

Simulation, fitting and gradients are not part of the library. `test/trim/runtests.jl` builds an executable from the same entry points with JuliaC and checks its results against the Julia functions.

!!! note "Julia 1.13"
    On Julia 1.13, `--trim=safe` rejects code in the dependencies of CensoredDistributions, which EpiBranch loads, so the build fails there. The `trim` job runs on 1.13 without failing the workflow until those packages pass.
