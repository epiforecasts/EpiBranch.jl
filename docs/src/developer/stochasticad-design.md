# Design: unbiased gradients through the race

Pathwise derivatives (a dual kernel, rate or external-hazard parameter, as `test/test_ad.jl` checks) hold the outbreak structure fixed. Each infection time is differentiated along the run, but who infected whom does not change. An outcome that jumps when the structure changes (containment probability, final size, peak incidence) then has a pathwise derivative of zero, which is wrong as an estimate of the derivative of its expectation. This page sets out how the race can be made to give unbiased gradients of such outcomes with [StochasticAD.jl](https://github.com/gaurav-arya/StochasticAD.jl). It is a design only: no code follows from it yet, and nothing in it has been run.

## Where the race makes a discrete decision

A derivative of an expectation picks up a term wherever a parameter changes which branch the run takes. In the race these are:

1. **Which proposal is a member's earliest.** `_propose!` compares `t < best[k]`, and `_Event` orders by `isless` on its time. The winner decides who infected the member.
2. **Whether a contact falls inside the infectious window.** `_draw_next_contact` returns the draw only when `nxt > dt`, and otherwise `Inf`. The window's close time depends on the parameter through the natural history and the interventions.
3. **Whether a composed risk blocks the contact.** `_proposal_blocked` evaluates the model's `transmission_risks` and the interventions' `competing_risk` at the proposed time. A probability risk is a comparison of a uniform draw with a probability, and a timed risk (isolation, quarantine) compares the contact time with the time the risk starts.
4. **Which people are seeded.** `seed!` picks `n_initial` nodes or households. This does not depend on a model parameter, so it needs no treatment.

Decisions 1 to 3 are all of the form "`a < b`, where `a` or `b` is a differentiable time or probability". A comparison of this form is what StochasticAD handles for a branch it can see.

## Approach

Write each decision so that StochasticAD sees it, and let `propagate` replay the rest of the run under the alternative outcome:

- **Probability risks** (decision 3) become a `rand(Bernoulli(p))` draw. StochasticAD then carries the alternative in which the contact is blocked when it was not, or the reverse, with a weight that gives the derivative of `p`.
- **Window and timing comparisons** (decisions 1 and 2) are comparisons of a differentiable time with another. They are written as a Bernoulli draw of the indicator of the comparison, so that an alternative is generated when a small change in the parameter would flip the comparison. How StochasticAD weights such an alternative for a threshold on a continuous variable has to be settled against its documentation when the first comparison is written.
- **The event queue** holds `(time, member, ref)` and compares times. For this to carry alternatives, the queue's entries have to hold a triple of the original time, the alternative time and the weight, in StochasticAD's `StochasticTriple`, with the order decided on the original value. A flipped comparison is an alternative branch that `propagate` runs forward with the queue as it would then be.
- **Radix heap and `Float64` keys** are used only when the time type is `Float64` (`_radix_capable`), so triples stay on the binary heap, as dual numbers already do.

The central difficulty is that an alternative has to change a decision made earlier in the run and then replay everything after it. In the race this is the proposals for every member the infection reaches, including blocked ones that are redrawn. This is the redesign that stopped work on the competing-risk loop (`_risks_block`) for branching processes. Two requirements follow:

- **Shared random numbers.** The original run and each alternative must use the same uniforms, so that the difference between them is due to the changed decision alone. The race draws through `rand(rng)` in `_draw_below` and in the risk evaluations, in the order the run asks for them, so a replay that takes a different path would shift every later draw. `CommonRandomNumbers` keeps a stream per `(id, purpose)` through `stream`, and the contact draws have to go through it, keyed by the pair and the proposal's number, for a replay to see the same uniforms.
- **A bounded replay.** Replaying the whole run for each alternative is quadratic in the number of decisions. The replay should start from the decision that flipped and re-process only the members whose earliest proposal it changes. The pairwise likelihood work on the people a changed infection time affects (#1373) has the same dependency structure, and the two can share the set of affected members.

## Check against an independent estimator

The score-function estimator (#1394) needs no change to the engine: the output times the derivative of the `loglikelihood` of the simulated record, taken with ForwardDiff. It applies where `infection_likelihood_compatible` holds, and not under contact tracing. The StochasticAD estimate is checked against it on a network and a household model without tracing, where both apply. Both are checked against a finite difference of the mean over many runs with common random numbers, and against the exact likelihood gradient where there is one, for the containment probability and the final size.

Relaxations of the threshold crossing (a sigmoid in place of the comparison) are biased. They belong in the benchmark as a baseline, not in the package.

## Package structure

StochasticAD stays out of the dependencies. The race is written against the type parameter `T` of the time, so a StochasticAD triple needs no method from EpiBranch where the comparisons are made through a function that the extension can overload. The proposal is a package extension, `EpiBranchStochasticADExt`, in the way the ForwardDiff and Enzyme extensions are. It would define the comparison hooks for the triple type and the Bernoulli draw for a probability risk, and the engine would call the hooks through one function per decision (`_before(a, b)` for decisions 1 and 2, `_draw_blocked(rng, p)` for decision 3), whose default methods are the plain comparison and `rand(rng) < p`. Whether the extension is worth keeping is decided by the check above: if the estimator is no better than the score function on the targets below, it stays in the benchmark.

## Targets

The derivatives that motivate this are those of the containment probability and the final size with respect to the isolation delay, the tracing coverage and the vaccine efficacy. Each is compared with a finite difference averaged over many runs with common random numbers, and with the exact likelihood gradient where one exists.

## Not covered

- Contact tracing: the tracing step reads the contacts of a case and the state of each, and the design above does not say how an alternative changes who is traced.
- `RoutedNetwork` and the count path, which do not run through the individual race in the same way.
