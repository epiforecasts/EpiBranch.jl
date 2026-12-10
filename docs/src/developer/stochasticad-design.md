# Design: unbiased gradients through the race

Pathwise derivatives (a dual kernel, rate or external-hazard parameter, as `test/test_ad.jl` checks) hold the outbreak structure fixed. Who infected whom does not change, so outcomes that jump with the structure (containment probability, final size, peak incidence) have a pathwise derivative of zero. This page sets out how the race can give unbiased gradients of such outcomes with [StochasticAD.jl](https://github.com/gaurav-arya/StochasticAD.jl). It is a design only: no code follows from it yet, and nothing in it has been run.

## Where the race makes a discrete decision

The discrete decisions in the race are:

1. **Which proposal is a member's earliest.** `_propose!` compares `t < best[k]`, and `_Event` orders by `isless` on its time.
2. **Whether a contact falls inside the infectious window.** `_draw_next_contact` returns the draw only when `nxt > dt`, and otherwise `Inf`.
3. **Whether a composed risk blocks the contact.** `_proposal_blocked` evaluates the model's `transmission_risks` and the interventions' `competing_risk` at the proposed time. A probability risk is a comparison of a uniform draw with a probability, and a timed risk (isolation, quarantine) compares the contact time with the time the risk starts.
4. **Which people are seeded.** `seed!` picks `n_initial` nodes or households. This does not depend on a model parameter.

## Approach

Write each decision so that StochasticAD sees it, and let `propagate` replay the rest of the run under the alternative:

- **Probability risks** (decision 3) become a `rand(Bernoulli(p))` draw.
- **Window and timing comparisons** (decisions 1 and 2) are comparisons of a differentiable time with another. They are written as a Bernoulli draw of the indicator of the comparison. How StochasticAD weights an alternative for a threshold on a continuous variable is to be settled when the first comparison is written.
- **The event queue** holds `(time, member, ref)` and compares times. Its entries become StochasticAD's `StochasticTriple`, ordered on the original value.
- **Radix heap** use is limited to `Float64` times (`_radix_capable`), so triples stay on the binary heap, as dual numbers do.

An alternative changes an earlier decision and replays everything after it: the proposals for every member the infection reaches, including blocked ones that are redrawn. Two requirements follow:

- **Shared random numbers.** The original run and each alternative must use the same uniforms, so that the difference between them is due to the changed decision alone. The contact draws go through `CommonRandomNumbers` `stream`, keyed by the pair and the proposal's number, instead of `rand(rng)` in `_draw_below` and the risk evaluations.
- **A bounded replay.** The replay starts from the decision that flipped and re-processes only the members whose earliest proposal it changes. The pairwise likelihood work (#1373) has the same dependency structure and can share the set of affected members.

## Check against an independent estimator

The score-function estimator (#1394) is the output times the derivative of the `loglikelihood` of the simulated record, taken with ForwardDiff. It applies where `infection_likelihood_compatible` holds, and not under contact tracing. The StochasticAD estimate is checked against it on a network and a household model without tracing. Both are checked against a finite difference of the mean over many runs with common random numbers, and against the exact likelihood gradient where there is one, for the containment probability and the final size.

Sigmoid relaxations of the comparison are biased and belong in the benchmark as a baseline.

## Package structure

A package extension, `EpiBranchStochasticADExt`, like the ForwardDiff and Enzyme extensions, keeps StochasticAD out of the dependencies. The engine calls one function per decision (`_before(a, b)` for decisions 1 and 2, `_draw_blocked(rng, p)` for decision 3), whose default methods are the plain comparison and `rand(rng) < p`. The extension overloads them for the triple type. If the estimator is no better than the score function on the targets below, it stays in the benchmark.

## Targets

Derivatives of the containment probability and the final size with respect to the isolation delay, the tracing coverage and the vaccine efficacy, each compared as above.

## Not covered

- Contact tracing: the design does not say how an alternative changes who is traced.
- `RoutedNetwork` and the count path, which do not run through the individual race in the same way.
