# Design: unbiased gradients through the race

Pathwise derivatives (a dual kernel, rate or external-hazard parameter, as `test/test_ad.jl` checks) hold the outbreak structure fixed. Who infected whom does not change, so outcomes that jump with the structure (containment probability, final size, peak incidence) have a pathwise derivative of zero. This page sets out how the race can give unbiased gradients of such outcomes with [StochasticAD.jl](https://github.com/gaurav-arya/StochasticAD.jl). The first slice, the probability decisions, and the window test for a pair's contact kernel are in `decision_gradient`, described in the next section. The rest is a design: no code follows from it yet.

## First slice: probability decisions

`decision_gradient` covers decision 3 where a probability blocks the contact (a leaky or all-or-nothing vaccine, leaky isolation) and every other draw against a probability: vaccine coverage, test sensitivity, transition and asymptomatic probabilities, tracing coverage. It is in the `EpiBranchStochasticADExt` extension. The engine draws each such decision through two hooks, `_draw_decision` and `_draw_below`, and the extension overloads them for a recording generator. With a stochastic triple as the probability it draws `rand(Bernoulli(p))` and keeps the draw. A parameter in the law of a sampled time (a delay or a duration) is differentiated through the log-density of the draw, as the score-function estimator does. The estimate of a run gains the outcome times that score. The race compares times on their values. A kernel parameter gets the continuous-threshold term of the kind described below for the earliest proposal and the window, as set out under "The window test for a kernel parameter". The isolation delay is the exception, described under "The isolation delay". A time that is itself a parameter raises an error through `_time_value`, as does a model on the count-level path.

The rest of the run is a pure function of the seed, the parameters and the value of each decision. The alternative of a decision is therefore a rerun from the seed with that decision forced. Only the decision that differs from the original run is forced; the others are drawn again from the stream. The extension wraps this rerun in `propagate`, with the kept draws as its argument. The estimate is `derivative_contribution` of the result, as `derivative_estimate` takes it (the extension calls `stochastic_triple` to keep the outcome of the run as well). `propagate` does not need to see inside the event loop. It only calls the function on the original draws and on the alternative it picks. The queue, the tracing records, the ring state and the capacity wrappers therefore need no copy.

Each draw is `Bernoulli(p)` with `p` a stochastic triple. The weights are those of the section on thresholds below: a draw that came up 0 with `p' > 0` has the alternative 1 with weight `p' / (1 - p)`, and a draw that came up 1 with `p' < 0` has the alternative 0 with weight `-p' / p`. StochasticAD supplies these weights and keeps one alternative per run, picked with probability proportional to its weight. The estimate of a run is the change in the outcome under that alternative times the total weight. The estimator is unbiased for a parameter that acts only through such probabilities.

We check it against a pair with a known derivative (`-λ d exp(-λ d (1 - e))` for the probability that a leaky vaccine blocks each of the contacts of a Poisson process of rate `λ` over an infectious period `d`), against the score-function estimator on a network, and against a finite difference of the mean over many runs with common random numbers on homogeneous, network and household models, and under contact tracing.

### The window test for a kernel parameter

A parameter of a pair's contact kernel on a network reaches the race through `_contact_time`, which replaces the draw of a contact and its comparison with the end of the window. In a recording run it is the split of the section on thresholds: a Bernoulli decision with `p = −expm1(m · logccdf(kernel, w))` for a window of length `w` and a rate multiplier `m`, kept like the other decisions. The time given the decision comes from one uniform, on the log-survival scale. The replay of a flipped decision runs the same split with plain numbers. The time is kept as a number, so the race stays in `Float64` (`_time_of_type`). The pathwise term of the conditional draw is not estimated, so an outcome that reads a time gets no derivative through it.

The window of a contact ends at the earlier of the close of the infectious window and the earliest contact the member has already been offered (`best`), and the split is against `min(dt, best)`. The race times stay `Float64`. The extension keeps, for each person, the derivative of their infection time (`rec.tangent`), which is that of the contact that infected them. A window ending at `best` moves with it. The derivative enters `p` as a triple, so `p'` includes the movement of the threshold. The derivative of the contact time given the decision, a function of the same uniform, is kept for the next window. A run that meets its first triple after a pair without one is run again with the split on from the start.

A risk that starts or ends at a time (`_constant_threshold`) is compared with the contact time at the point of infection. The comparison is settled, whatever the parameter, when the time is at or after the end of every window of the infector, which is where an isolation with no release closes the window. Any other such risk raises an error. The extension also refuses contact tracing, ring vaccination, capacity wrappers, a finite time horizon, and a contact drawn again after a block (`_time_at_log_survival`).

The estimator is unbiased for outcomes that depend on the run only through who is infected. The checks with known answers are the pair (`d exp(−λ d)`), a path network (`1 + Σ q^k` over the distance `k`) and two seeds competing for a third person (`θ/(θ + 1) (1 − exp(−(θ + 1) d))`, the probability that the first contact is from the faster seed and inside the period). A ring with chords, so with cycles, is checked against a finite difference, with and without a cap on cases and an isolation that closes the window.

Against the score-function estimator on a ring of 150 people with chords and a final size outcome, the estimates agree. The standard error of this estimator is about 1.7 to 1.9 times larger over the same number of runs, which also take two to three times as long. It does not beat the score function where that applies, but it applies where the score function does not, in particular with `max_cases`, which the score function refuses.

### The isolation delay

The delay of an isolation, which decides whether a contact comes before the end of the infectious period of a case, is differentiated pathwise where the race can do it exactly. That is a `NetworkProcess` with a single intervention, an `Isolation` with no release, no leak and a delay that is a distribution. The extension keeps the start of the isolation as a law (`_isolation_delay`) and never draws it. Each contact of the case is a decision with the probability that the isolation starts after it, given the earlier contacts: the start is known to lie in `[lower, upper)`, and the decision narrows that interval. The probability is a ratio of survival functions of the delay law. The estimator is checked on a pair with a known answer and against a finite difference on rings of 40, 160 and 640 nodes. Once the run is over, the start is drawn from the delay law truncated to that interval and recorded as a plain number. An outcome that reads the isolation sees a value from the right law but gets no derivative through it. Other delays, and a delay in a model with other interventions, keep the score estimate.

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

A comparison `T < c` of a time `T` with law `F(·; θ)` against a threshold `c` already realised in the run (`dt`, the earliest incumbent proposal `best`, or the start of an isolation) is split into a discrete draw and a continuous draw. With `p = F(c; θ)`, a function of `θ` through both the law of `T` and `c`:

1. Draw the decision `D ~ Bernoulli(p)`.
2. Draw `T` given `D` by inverting the conditional CDF with a second uniform `V`, on the log-survival scale as set out below.

Then `E[g] = p E[g | D = 1] + (1 − p) E[g | D = 0]`, so

```
d E[g] / dθ = p' (E[g | D = 1] − E[g | D = 0]) + p d E[g | D = 1] / dθ + (1 − p) d E[g | D = 0] / dθ.
```

StochasticAD's Bernoulli gives the first term. With `p' > 0` a realised `D = 0` has the alternative `D = 1` with weight `p' / (1 − p)`. With `p' < 0` a realised `D = 1` has the alternative `D = 0` with weight `−p' / p`. The last two terms are the pathwise derivatives of the conditional draws, held in the dual part of the triple. Because `p'` includes the movement of the threshold, no boundary term is added. This holds for a threshold that is continuous in `θ`, which includes `min(dt, best)`. The estimator is unbiased for the comparisons that belong to a draw, as set out under "Which comparisons belong to a draw" below.

### The split on the log-survival scale

The split is written on the log-survival scale. With `ℓ = logccdf(F, c)`, so that `1 − p = exp(ℓ)`:

- `D = 1` (the contact is before `c`) has probability `p = −expm1(ℓ)`, and `D = 0` has probability `exp(ℓ)`.
- Given `D = 0`, `T = invlogccdf(F, ℓ + log V)`.
- Given `D = 1`, `T = invlogccdf(F, log1p(V expm1(ℓ)))`.
- The weights are `p' / (1 − p) = −ℓ'` for the alternative `D = 1`, and `−p' / p = ℓ' exp(ℓ) / (−expm1(ℓ))` for the alternative `D = 0`.

`log1p` and `expm1` keep the split precise as `p` approaches 1. Both branches take `T` from the same `V`, so the alternative of a run reuses the uniform of the original. The pair `(U_D, V)` is keyed by the pair and the attempt.

### Which comparisons belong to a draw

The comparison belongs to the quantity realised later in the run. The argument above holds for it conditional on everything realised before. A proposal compared with `best` or `dt` uses the CDF of the proposal. A tracing time compared with a contact time already proposed uses the CDF of the trace delay at `t − trigger`. A timed risk compared with a contact time uses the CDF of the contact.

A comparison of two quantities that are both already realised has no draw to attach a weight to. When the outcome changes as one of two earlier draws crosses the other, the estimator misses that part of the derivative. The comparisons of this kind are:

- The order of events in the event queue, which is ordered on the original value of each time. Where the order in which two events are handled changes the run, the comparison between them has no draw. These places are a capacity wrapper that admits traces first come, first served, the offer and ring state of contact tracing (`_trace_offered`, `_ring_remaining`, `_ring_propagated`), and the `not_before` bound on a trace.
- A comparison of two times fixed by earlier draws, such as the start of an isolation against the end of a window set at the same step.
- A comparison of a time with an atom, such as a fixed delay against a fixed generation time.

The engine refuses these under StochasticAD with an error, for the kernel parameter of a network (see the window test above for the list). A model outside that slice is not called unbiased.

The law needs a `logccdf` and an `invlogccdf` (or a `cdf` and a `quantile`) that are differentiable in the parameters, as the exponential and Weibull laws have. Other laws error.

### One split for a proposal

`_propose!` compares a proposal with both `dt` and `best`. The proposal is accepted when `T < dt` and `T < best`, which is the event `T < m` with `m = min(dt, best)`. The split is therefore one comparison against `m`, with one Bernoulli draw with `p = F(m; θ)` and one `V`. The comparison of `dt` with `best` is a comparison of two realised times, covered in the previous subsection.

### Checks with known answers

Each check has a closed form and tests a different part of the estimator. All use exponential laws. Each estimate must match the exact value within the Monte Carlo error.

- The Bernoulli term. On a `HomogeneousProcess` with a fixed infectious window of length `d`, a single seed makes at least one contact with probability `1 − exp(−λ d)`, with derivative `d exp(−λ d)` in `λ`.
- The pathwise conditional terms. `E[min(T, d)] = (1 − exp(−λ d)) / λ`, with derivative `−(1 − exp(−λ d)) / λ² + d exp(−λ d) / λ` in `λ`.
- A threshold that moves with the parameter. With `d = θ`, the derivative of `E[min(T, θ)]` in `θ` is `exp(−λ θ)`.
- The comparison with `best`. For an earlier proposal `T₂` with rate `λ₂` and a later proposal `T₁` with rate `λ₁`, `P(T₁ < T₂) = λ₁ / (λ₁ + λ₂)`, with derivatives `λ₂ / (λ₁ + λ₂)²` in `λ₁` and `−λ₁ / (λ₁ + λ₂)²` in `λ₂`.
- The single split against `min(d, T₂)`. `P(T₁ < min(d, T₂)) = λ₁ / (λ₁ + λ₂) (1 − exp(−(λ₁ + λ₂) d))`.

## Check against an independent estimator

The score-function estimator (#1394) is the output times the derivative of the `loglikelihood` of the simulated record, taken with ForwardDiff. It applies where `infection_likelihood_compatible` holds, and not under contact tracing. The StochasticAD estimate is checked against it on a network and a household model without tracing. Under tracing and on a `RoutedNetwork` with tracing the only reference is the finite difference below. Both are also checked against a finite difference of the mean over many runs with common random numbers, and against the exact likelihood gradient where there is one, for the containment probability and the final size.

Sigmoid relaxations of the comparison are biased and belong in the benchmark as a baseline.

## Contact tracing

Tracing adds three decisions to the race, all made in `trace_contacts!` and the actions it admits:

1. Whether a contact is traced. `traces` compares a uniform draw with the tracing probability (`trace_rate`, and `traceable` on a route), which makes it a probability risk. While `traces` returns a `Bool`, it cannot be written as `rand(rng, Bernoulli(p)) == 1`: the comparison makes the draw a boolean, and StochasticAD fails with "Output of boolean predicate cannot depend on input". `traces` therefore returns the integer draw, and the engine tests it with `iszero`. The draw comes from a hook, `_draw_traced(rng, p)`, in the style of `_draw_blocked` (decision 3): its default method is `rand(rng) < p`, and the extension overloads it to keep the draw an integer value. The derivative with respect to the tracing coverage comes from this draw.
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
- Decision 3 applies a risk only on the routes it reaches. `risk_applies` lets isolation and quarantine cut every route unless `OnRoutes` narrows them, so a household route stays open when isolation is narrowed to a community route. A changed isolation time changes the blocked contacts on the cut routes alone.
- Tracing names a contact with the highest `traceable` probability among the routes that reach them and can trace from the earliest `contacts_from` time. The tracing draw is therefore one per pair and not one per route, and a changed route proposal changes the trace time of the pair only if it changes the earliest `contacts_from`.

The per-route proposals change the replay in one way. Which route infects a person is recorded as `:infection_route`, and it fixes which windows and cuts apply to that person afterwards. An alternative that changes the winning route for a person therefore changes the route of infection that later logic reads, and the replay has to take it from the alternative rather than the original run. Shared random numbers are keyed by the pair, the route and the proposal number, so the draw of a route does not move when the proposal of another route changes. Where a route proposes its own contacts without listing them, the key uses the proposed person's id, as it does on a `NetworkProcess`.

## Package structure

A package extension, `EpiBranchStochasticADExt`, like the ForwardDiff and Enzyme extensions, keeps StochasticAD out of the dependencies. The engine calls one function per decision (`_before(a, b)` for decisions 1 and 2, `_draw_blocked(rng, p)` for decision 3), whose default methods are the plain comparison and `rand(rng) < p`. The extension overloads them for the triple type. If the estimator is no better than the score function on the targets below, it stays in the benchmark.

## Targets

Derivatives of the containment probability and the final size are taken with respect to the isolation delay, the tracing coverage and the vaccine protection, each compared as above. The tests cover both outcomes for the tracing coverage and the vaccine protection on a network, and for the isolation delay, the tracing delay and the incubation period (as the mean of an exponential law). Each derivative is compared with a finite difference of the mean over common random numbers. The window and a timed risk are also checked on a pair with a closed form: an exponential contact time of mean `g` and an exponential infectious period or isolation delay of mean `θ` give an infection probability of `θ / (θ + g)`. The earliest of two proposals is checked on a susceptible with two seeds, infected with probability `1 - (g / (θ + g))^2`.

## Spread of the estimate with outbreak size

The spread of the estimate grows with outbreak size. We measured it on a ring network of 40, 160 and 640 nodes with one seed, 2000 runs and a cap of a quarter of the nodes, against a central finite difference with common random numbers. The table gives the standard deviation of one run's estimate, then that of one run's finite difference, for the final size.

| Parameter | Nodes | Estimate | Finite difference |
|---|---|---|---|
| Tracing coverage | 40, 160, 640 | 48, 90, 122 | 21, 36, 37 |
| Vaccine efficacy | 40, 160, 640 | 75, 741, 1671 | 34, 139, 276 |
| Isolation delay (mean of an exponential) | 40, 160, 640 | 15, 118, 950 | 3.6, 17, 85 |

The estimates agree with the finite difference within their standard errors. In each row the standard error at 160 nodes is larger than at 40, as `test/test_decision_gradient.jl` checks. For tracing coverage and vaccine efficacy the ratio of the two spreads stays at about two to six. For the isolation delay it rises from about four to about eleven. At 640 nodes the final size therefore needs roughly a hundred times as many runs as the finite difference for the same precision. The spread of the containment probability does not grow with network size. At 640 nodes with a cap of 160 almost no run is contained, and both the estimate and the finite difference are zero.

## Not covered

- The count path, which does not run through the individual race.
