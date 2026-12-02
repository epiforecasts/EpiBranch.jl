`extinction_probability(R, Inf)` returns the Poisson limit instead of `NaN`, and `extinction_probability(0.0, k)` returns 1, as `extinction_probability(Poisson(0.0))` does, instead of throwing.
