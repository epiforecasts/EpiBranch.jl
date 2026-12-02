Five extension contracts are settled before 0.2.0:

- `wrapped_intervention(wrapper)` is the public accessor for the intervention an `InterventionWrapper` wraps; the default returns the `intervention` field, and a wrapper that stores it under another name defines a method.
- `doses_between(budget, t0, t1; group)` reads the whole doses of the periods that begin in `[t0, t1)` from the budget a `population_ledger` receives.
- `required_dose`, `has_required_dose(rule, ind, vacc_t)` and `required_dose_labels(rule)` are public, and `RingVaccination(requires_dose = ...)` accepts a rule of your own.
- `NetworkProcess` and `RoutedNetwork` no longer take `eager`: the population is always created lazily, and `realise!` creates the rest. `populate!` is removed; the satellites call `lazily_populate!`.
- `terminal_certainty` is public and documented.
