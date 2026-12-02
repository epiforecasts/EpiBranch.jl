Five extension contracts are settled before 0.2.0:

- `wrapped_intervention(wrapper)` is the public accessor for the intervention an `InterventionWrapper` wraps. Core reads it only through this function, which returns the `intervention` field unless a wrapper defines it, so a wrapper can store the intervention under another name.
- The budget a `population_ledger` receives can be read with `doses_between(budget, t0, t1; group)`, the whole doses of the periods that begin in `[t0, t1)`.
- The dose prerequisite is public: `required_dose` returns `nothing`, a `Symbol`, or a rule of your own, `has_required_dose(rule, ind, vacc_t)` decides whether a person meets it, and `required_dose_labels(rule)` names the doses it reads so the order of the stack is still checked. `RingVaccination(requires_dose = ...)` accepts such a rule.
- `NetworkProcess` and `RoutedNetwork` no longer take `eager`: the population is always created lazily, and `realise!` creates the rest. `populate!` is removed; the satellites call `lazily_populate!`.
- `terminal_certainty` is public and documented, so a custom terminal transition can declare it.
