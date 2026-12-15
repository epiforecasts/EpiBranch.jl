# Compiled library

The closed-form functions for negative binomial offspring can be compiled into a standalone executable or shared library with `juliac`, which ships with Julia 1.12 and later. The result needs no Julia installation to run, so it can be called from C, or from R or Python through their C interfaces.

`trim/entry.jl` in the repository defines these C-callable functions, each taking and returning `double` except for the integer chain size:

- `extinction_probability(R, k)`
- `probability_contain(R, k, ind_control, pop_control)`
- `proportion_transmission(R, k, prop_cases)`
- `proportion_cases_individual(R, k, prop_transmission)`
- `chain_size_logpdf(R, k, size)`

A function returns `NaN` where the Julia function throws, because an exception that reaches the host process ends it.

To build the shared library, use a project that has EpiBranch and Distributions installed:

```sh
julia --project juliac.jl --output-lib libepibranch --compile-ccallable \
    --trim=safe --experimental trim/entry.jl
```

Here `juliac.jl` is the file in `share/julia/juliac` of the Julia installation. The library starts the Julia runtime on its first call, so the C program only declares the functions and links against it:

```c
double extinction_probability(double R, double k);
```

Simulation, fitting and gradients are not part of the library: they depend on code that is only resolved at run time, which `--trim=safe` rejects. `test/trim/runtests.jl` builds an executable from the same entry points and checks its results against the Julia functions.
