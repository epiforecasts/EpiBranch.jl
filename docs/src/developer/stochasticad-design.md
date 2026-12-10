# Design: unbiased gradients through the race

Pathwise derivatives (a dual kernel, rate or external-hazard parameter, as `test/test_ad.jl` checks) hold the outbreak structure fixed. Who infected whom does not change, so outcomes that jump with the structure (containment probability, final size, peak incidence) have a pathwise derivative of zero. This page sets out how the race can give unbiased gradients of such outcomes with [StochasticAD.jl](https://github.com/gaurav-arya/StochasticAD.jl). It is a design only: no code follows from it yet, and nothing in it has been run.

## Discrete decisions in the race

The race makes four discrete decisions:

1. Which proposal is the earliest for a member. `_propose!` compares `t < best[k]`, and `_Event` orders by `isless` on its time.
2. Whether a contact falls inside the infectious window. `_draw_next_contact` returns the draw only when `nxt > dt`, and otherwise `Inf`.
3. Whether a composed risk blocks the contact. `_proposal_blocked` evaluates the model's `transmission_risks` and the interventions' `competing_risk` at the proposed time. A probability risk is a comparison of a uniform draw with a probability, and a timed risk (isolation, quarantine) compares the contact time with the time the risk starts.
4. Which people are seeded. `seed!` picks `n_initial` nodes or households. This does not depend on a model parameter.

## Approach

Write each decision so that StochasticAD sees it, and let `propagate` replay the rest of the run under the alternative:

- Probability risks (decision 3) become a `rand(Bernoulli(p))` draw.
- Window and timing comparisons (decisions 1 and 2) are comparisons of a differentiable time with another. They are written as a Bernoulli draw whose probability is the conditional probability of the comparison, as set out in the next section, and the continuous value is then drawn from its law given the outcome.
- The event queue holds `(time, member, ref)` and compares times. Its entries become the `StochasticTriple` of StochasticAD, ordered on the original value.
- Radix heap use is limited to `Float64` times (`_radix_capable`), so triples stay on the binary heap, as dual numbers do.

An alternative changes an earlier decision and replays everything after it: the proposals for every member the infection reaches, including blocked ones that are redrawn. Two requirements follow:

- Shared random numbers. The original run and each alternative must use the same uniforms, so that the difference between them is due to the changed decision alone. The contact draws go through `CommonRandomNumbers` `stream`, keyed by the pair and the number of the proposal, instead of `rand(rng)` in `_draw_below` and the risk evaluations.
- A bounded replay. The replay starts from the decision that flipped and re-processes only the members whose earliest proposal it changes. The pairwise likelihood work (#1373) has the same dependency structure and can share the set of affected members.

## The weight of an alternative at a threshold on a continuous time

A comparison such as `nxt > dt` has no derivative along a run, and the indicator of it is not a Bernoulli draw with a known probability until the randomness of one side is integrated out. The rule is to split the comparison into a discrete draw and a continuous draw given its outcome.

Take a time `T` with law `F(·; θ)` and a threshold `c` that has already been realised in the run (`dt`, the earliest incumbent proposal `best`, or the start of an isolation). The decision is `T < c`. Write `p = F(c; θ)`, which depends on `θ` through the law of `T` and through `c` (a dual, or a triple). Then:

1. Draw the decision `D ~ Bernoulli(p)`. This is the draw StochasticAD recognises.
2. Draw `T` given the decision by inverting the conditional CDF with a second uniform `V`: `T = Q(V p; θ)` if `D = 1`, and `T = Q(p + V (1 − p); θ)` if `D = 0`. Both are differentiable in `θ` and in `c`.

This is the exact decomposition `E[g] = p E[g | D = 1] + (1 − p) E[g | D = 0]`, so

```
d E[g] / dθ = p' (E[g | D = 1] − E[g | D = 0]) + p d E[g | D = 1] / dθ + (1 − p) d E[g | D = 0] / dθ.
```

StochasticAD's Bernoulli gives the first term. With `p' > 0` only a realised `D = 0` carries an alternative, `D = 1`, with weight `p' / (1 − p)`. With `p' < 0` only a realised `D = 1` carries an alternative, `D = 0`, with weight `−p' / p`. The expected weight times the change in the output is then `p' (E[g | D = 1] − E[g | D = 0])` in both cases. The last two terms are the pathwise derivatives of the conditional draws, which the dual part of the triple carries. The total, and so the estimator, is unbiased. The step `p'` includes the movement of the threshold, because `p = F(c; θ)` and `c` carries its own derivative. No separate boundary term is added.

Four consequences fix how this is written:

- The alternative takes its continuous value from the same `V`, by the other branch of the inverse CDF. The original run and the alternative then differ only in the decision. If the alternative drew a fresh `V`, the replay would add the variance of a second draw and the shared random numbers requirement above would not hold. The pair `(U_D, V)` is keyed by the pair and the attempt.
- The comparison belongs to the quantity realised later in the run, which is conditioned on the one realised earlier. A proposal compared with `best` or `dt` uses the CDF of the proposal. A tracing time compared with a contact time already proposed uses the CDF of the trace delay at `t − trigger`. A comparison of two quantities that are both already realised has no draw left and gives no alternative. Each comparison is counted once, so the terms of different decisions add and do not repeat.
- The law needs a `cdf` and a `quantile` that are differentiable in the parameters. The exponential and Weibull laws have closed forms. A law without a differentiable quantile is not covered and errors, and it is not given a relaxation.
- A time with an atom (a fixed delay compared with a fixed generation time) has a jump with positive probability, and the derivative of the expectation is not given by the weight above. Such ties are not handled and the engine should refuse them under StochasticAD.

The weight grows as `p' / (1 − p)` when `p` is near 1 and as `−p' / p` when it is near 0, so the variance is large for decisions that are almost certain. The comparison with the score-function estimator and the finite difference below shows whether it is acceptable. A sigmoid relaxation, `σ((c − T) / h)`, is biased by an amount that depends on the bandwidth `h` and is only a benchmark.

The first code change is checked on one decision with a known answer. A single seed on a `HomogeneousProcess` with an exponential contact law and a fixed-length infectious window of length `d` has `p = 1 − exp(−λ d)`, so the probability that the seed makes at least one contact has the exact derivative `d exp(−λ d)` with respect to `λ`. The estimator must match it within the Monte Carlo error, before the decision is used inside a longer run.

## Check against an independent estimator

The score-function estimator (#1394) is the output times the derivative of the `loglikelihood` of the simulated record, taken with ForwardDiff. It applies where `infection_likelihood_compatible` holds, and not under contact tracing. The StochasticAD estimate is checked against it on a network and a household model without tracing. Under tracing and on a `RoutedNetwork` with tracing the only reference is the finite difference below. Both are also checked against a finite difference of the mean over many runs with common random numbers, and against the exact likelihood gradient where there is one, for the containment probability and the final size.

Sigmoid relaxations of the comparison are biased and belong in the benchmark as a baseline.

## Contact tracing

Tracing adds three decisions to the race, all made in `trace_contacts!` and the actions it admits:

1. Whether a contact is traced. `traces` compares a uniform draw with the tracing probability (`trace_rate`, and `traceable` on a route), so it is a probability risk and is written as a `rand(Bernoulli(p))` draw like decision 3. The derivative with respect to the tracing coverage comes from this draw.
2. When the tracing happens. The trace time is the trigger time plus a sampled delay, and it is compared with other times: the contact's infection time, its own transmission times and `not_before`. These are comparisons of differentiable times, handled as decisions 1 and 2 are.
3. Whether a traced contact is isolated before they transmit. A quarantine or isolation action starts at the trace time and enters the contact's `competing_risk` as a timed risk. A contact is blocked when the start of the risk is earlier than their contact time, which is a timed comparison as in decision 3.

An alternative that changes any of these changes the state that tracing reads, so the replay has to re-run tracing as well as the proposals. A changed infection time, infector or trace changes who is traced and who is then isolated. For every person whose infection, infector or tracing differs from the original run, the replay:

- re-runs `trace_contacts!` for that person's infector with the new contacts and times, drawing the tracing uniform and the delay from the same stream as before, keyed by the pair and the attempt, so an unchanged pair gets the same draw;
- re-applies the intervention actions that tracing admits, and with them the capacity wrappers: a changed trace can use or free a unit of capacity that another person's trace then gets or loses, so the replay covers every trace admitted after the first changed one;
- recomputes the competing risks, and with them the proposals, of the people whose isolation or quarantine time moved, then continues with anyone they would have infected.

The record of offers (`_trace_offered`) and ring state (`_ring_remaining`, `_ring_propagated`) live in the state of the person and are written during the run. The replay has to give each alternative its own copy, as it does for the event queue, or an alternative would inherit offers the original run made.

The score-function estimator does not apply under tracing, so the check differs. The reference is a finite difference of the mean outcome over many runs with common random numbers, on a small network with tracing: the same stream keys as above, with the parameter moved by a small step in each direction. The StochasticAD estimate must agree with it within the Monte Carlo error, for the derivatives with respect to the tracing coverage and the isolation delay. The network is small enough for the finite difference to be precise with few runs. The check is repeated with a capacity limit, because that is where the replay of later traces matters.

## Routed networks

On a `RoutedNetwork` a pair can meet by several routes, each with its own kernel, window and cuts. The decisions are the same, but they are made per route and per pair:

- Each route proposes its own contact time for the pair, so decision 1 compares proposals across routes as well as across members: the earliest proposal over routes wins, and the others are kept. The comparison is made on the route-level proposals, and each route's proposal records its route in the event queue triple, so the event is `(time, member, ref, route)`.
- Decision 2 uses the window of the route, which opens at its own `from` state and closes at the earliest of its `until` states, so a window edge that depends on the time of another state is a comparison of two differentiable times.
- Decision 3 applies only the risks that apply to the route: `risk_applies` makes isolation and quarantine cut a route only where it is `removed_by_interventions`, so a household route stays open when a community route is cut. A changed isolation time changes the blocked contacts on the cut routes alone.
- Tracing names a contact with the highest `traceable` probability among the routes that reach them and can trace from the earliest `contacts_from` time. The tracing draw is therefore one per pair and not one per route, and a changed route proposal changes the trace time of the pair only if it changes the earliest `contacts_from`.

The per-route proposals change the replay in one way. Which route infects a person is recorded as `:infection_route`, and it fixes which windows and cuts apply to that person afterwards. An alternative that changes the winning route for a person therefore changes the route of infection that later logic reads, and the replay has to take it from the alternative rather than the original run. Shared random numbers are keyed by the pair, the route and the proposal number, so the draw of a route does not move when the proposal of another route changes. Where a route proposes its own contacts without listing them, the key uses the proposed person's id, as it does on a `NetworkProcess`.

## Package structure

A package extension, `EpiBranchStochasticADExt`, like the ForwardDiff and Enzyme extensions, keeps StochasticAD out of the dependencies. The engine calls one function per decision (`_before(a, b)` for decisions 1 and 2, `_draw_blocked(rng, p)` for decision 3), whose default methods are the plain comparison and `rand(rng) < p`. The extension overloads them for the triple type. If the estimator is no better than the score function on the targets below, it stays in the benchmark.

## Targets

Derivatives of the containment probability and the final size with respect to the isolation delay, the tracing coverage and the vaccine efficacy, each compared as above.

## Not covered

- The count path, which does not run through the individual race.
