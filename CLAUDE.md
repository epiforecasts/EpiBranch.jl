# EpiBranch.jl

A Julia framework for branching-process models of infectious disease outbreaks,
consolidating what three R packages from the epiverse-trace ecosystem do onto
one shared engine with composable layers:

- **simulist** (https://github.com/epiverse-trace/simulist) — line list and
  contact tracing data from branching process outbreaks
- **epichains** (https://github.com/epiverse-trace/epichains) — transmission
  chain statistics
- **ringbp** (https://github.com/epiforecasts/ringbp) — isolation, contact
  tracing and ring vaccination, and the containment probability under them

Where a closed-form result exists (extinction probability, expected chain size,
offspring distribution fitting, as in
https://github.com/epiverse-trace/superspreading), prefer it to simulation.
Simulate what has no closed form, such as containment under a combination of
interventions.

EpiBranch is one package. Every transmission structure, the network
(`src/networks/`) and household (`src/households/`) models included, lives in
core and extends the seams that a structure written outside the package would.
Code that needs a package core does not depend on goes in an extension under
`ext/`, as `EpiBranchGraphsExt` does for Graphs.jl. The check that a structure
can be written from outside the package is `test/test_outside_structure.jl`: a
small test-only structure in `test/testutils/outside_structure.jl` that reaches
EpiBranch only through public names, checked with ExplicitImports. If a new
structure needs a seam that is not public, make that seam public and document
it in the extending guide first.

## Design

The architecture lives in [`docs/src/design.md`](docs/src/design.md), and the
design principles and extension rules in
[`docs/src/contributing.md`](docs/src/contributing.md) — read both first. Keep
design.md to high-level concepts: it names no hook signatures, and the concrete
contracts (those signatures, the reserved keys table for `Individual.state`,
worked examples) are in the extending guide under `docs/src/tutorials/`:
[`writing-interventions.md`](docs/src/tutorials/writing-interventions.md),
[`intervention-hooks.md`](docs/src/tutorials/intervention-hooks.md),
[`new-structures.md`](docs/src/tutorials/new-structures.md) and
[`extending-reference.md`](docs/src/tutorials/extending-reference.md) (the
reserved keys table).

The rule that matters most, from contributing.md's "Extension by dispatch": new
behaviour is added by defining a new type and a method, not by growing options
on an existing struct. A `Union` field whose members trigger different
branches, a `Symbol` that switches behaviour inside a function, or a `Bool`
that selects a policy each mean a seam is in the wrong place.

Before adding a field, keyword or flag to an existing type, or a branch to an
engine loop, work through these:

1. **Which existing seam covers it?** The dispatched verbs are
   `keep_active`, `competing_risk`, `transmission_risks`, `is_eligible`,
   `should_stop`, `trace_contacts!`, `intervention_actions` and
   `loglikelihood`. The rest of the variation is a value a caller supplies: a
   `Transition` in the progression, an attribute builder (a `(rng, ind)`
   callable, which `clinical_presentation` and `demographics` return and
   `group_attribute` dispatches), and a `Real`, `Distribution` or
   `(rng, ind)` callable wherever a delay or a probability is read. Prefer one
   of these to a new option.
2. **If none fits, add a dispatched trait with a default**, and document it in
   the extending guide, so the variant can be written from outside the
   package. A seam nobody outside can reach is not a seam (principle 4).
3. **Engine loops should ask the composed layers, never decide for them.** A
   race or stepping loop that decides what a named intervention does to whom,
   reads a state key an intervention owns, or keeps its own record of what has
   already been done to whom has taken a policy decision into core. Where a
   loop needs a fact about an intervention, the shape is a documented trait
   with a conservative default that the intervention's own author opts out of,
   as `infection_likelihood_compatible` is asked; a method the engine keeps on
   its own built-ins is reachable only from inside the package. Several loops
   do not meet this yet, so adding a case to one of them is the thing to
   justify, and matching the existing shape is not justification. The count
   path (`count_rule` and the daily-count `simulate`) is the one route to
   counts and takes only the models it can reduce exactly: any other model
   falls back to the individual race, and a vaccination campaign reaches it
   through the dose traits (`gives_group_doses` and the `dose_*` methods).
   `MassVaccination` and the `Scheduled` and `CapacityConstrained` wrappers
   still reach it by name, through internal methods; the guard in
   `test/test_quality.jl` lists them, and the list should not grow. Teaching
   it about an intervention in its own code, or adding a second route to
   counts, rebuilds the generation-stepped engine that was removed.
4. **Say in the pull request which seam was used**, or which was considered
   and why it did not fit. A new `Bool`, `Symbol` or `Union` field on a core
   type, or a new verb alongside an existing one, needs that justification.

The test, as contributing.md puts it: can a plausible new variant be added without
editing the component's source? If not, the varying part belongs in a
dispatched-on trait.

## Conventions

1. **Distributions from Distributions.jl**: a delay, an offspring distribution
   or a contact-interval kernel is a standard `Distributions.jl` type wherever
   one exists, passed as it is. Do not wrap one in a distribution type of our
   own: the user would lose access to methods of that family, including
   `truncated`, `convolve`, `fit_mle`, `partype` and any later additions
   that the wrapper does not forward. A univariate law with no standard family
   subtypes the matching `UnivariateDistribution` and implements `rand`, `logpdf`,
   `cdf`, `minimum` and `maximum`. A kernel, such as one defined by an
   arbitrary hazard, is a `ContinuousUnivariateDistribution` and also
   implements `logccdf`, `invlogccdf`, `loghazard` and `cumhazard` directly,
   as `_CalendarScaledKernel` in `src/pair_kernels.jl` does, because the
   engine draws in log-survival and the pairwise likelihood works in hazards.
   An internal, unexported wrapper is allowed where the standard types cannot
   do the job, with the reason in a comment at its definition:
   `_TruncatedSkewNormal` in `src/distributions.jl` truncates `SkewNormal`,
   which has no `cdf`; `_ChainSizeLaw` and `_ChainLengthLaw` in
   `src/likelihood_dists.jl` subtype `Distribution` only so a model can sit on
   the right-hand side of Turing's `~`.
2. **DataFrames output**: line lists and chain statistics returned as
   DataFrames, matching epidemiological conventions (one row per case or per
   contact pair).
3. **Reproducibility**: explicit RNG threading for reproducible parallel
   simulations.

## Style

- Use British English in all documentation and comments ("modelling",
  "behaviour", etc.)
- Prefer explicit types over duck typing for the core simulation types
- Document all public functions with docstrings
- Write tests alongside implementation
- Keep the package self-contained — no dependency on EpiAware.jl (it will be
  redesigned)
- PrimaryCensored.jl is available and stable if needed for delay distribution
  censoring
