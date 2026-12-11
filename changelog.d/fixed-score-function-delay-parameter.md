`score_function_gradient` now throws an `ArgumentError` for a parameter that enters an intervention, such as the rate of an `Isolation` delay, because the likelihood does not include interventions.
