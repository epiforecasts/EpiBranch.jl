# Design: unbiased gradients through the race

Pathwise derivatives (a dual kernel, rate or external-hazard parameter, as `test/test_ad.jl` checks) hold the outbreak structure fixed. Who infected whom does not change, so outcomes that jump with the structure (containment probability, final size, peak incidence) have a pathwise derivative of zero. `decision_gradient` gives unbiased gradients of such outcomes with [StochasticAD.jl](https://github.com/gaurav-arya/StochasticAD.jl) for the parameters in the table below. The parts of the design that are not built are listed under "Planned".

## Status

All tests are in `test/test_decision_gradient.jl`. The estimator lives in the `EpiBranchStochasticADExt` extension and is called through `decision_gradient`.

| Decision or parameter | Status | Where it is tested |
|---|---|---|
| Probability decisions: vaccine efficacy and coverage, leak of isolation, test sensitivity, transition and asymptomatic probabilities, tracing coverage | Implemented, as a Bernoulli draw | "a pair with a known answer", "tracing coverage on a network", "leaky protection in households, with two parameters" |
| Other yes/no decisions keep their original draw in a replay | Implemented, on keyed streams | "a replay keeps the other decisions on their draws" |
| Parameter in the law of a delay or duration (isolation delay, tracing delay, incubation period) | Implemented, as the score function of the draw added to the estimate | "a parameter in the law of a delay, with the outcome against a finite difference" |
| Isolation delay, on a `NetworkProcess` with one `Isolation` that has no release and no leak | Implemented, pathwise through each contact | "an isolation delay is differentiated through the contacts it precedes" |
| Contact kernel parameter of a `NetworkProcess` (decisions 1 and 2) | Implemented, for the cases listed under "Refused" | "a contact kernel parameter, through whether the contact falls in the window", "a kernel parameter on a network with cycles, against a finite difference" |
| Contact kernel parameter together with contact tracing, ring vaccination or a capacity limit | Designed, refused | "a kernel parameter is refused where the comparisons it needs have no draw" |
| Rate or kernel parameter on a `HomogeneousProcess`, `HouseholdProcess` or `RoutedNetwork` | Designed for routed networks, refused | "a parameter in a transmission rate is refused", "a rate or kernel parameter on a routed network is refused", "a kernel parameter in a household process is refused" |
| A parameter that is itself a time (a fixed delay, a window, a duration) | Refused | "a parameter that is a fixed time is refused" |
| Count-level path | Refused | "a model on the count-level path is refused" |
| Which people are seeded (decision 4) | Does not depend on a model parameter | |

Two different parameters are called "tracing" in this page. The probability of tracing a contact (`trace_rate`, the coverage) is a probability decision and is checked under contact tracing. A parameter of the contact kernel, which decides whether a contact falls inside the infectious window, is refused under contact tracing, because tracing changes the order in which contacts are handled. A tracing delay is differentiated by the score function of its draw and is checked under tracing.

## Implemented

### Probability decisions

`decision_gradient` covers decision 3 where a probability blocks the contact (a leaky or all-or-nothing vaccine, leaky isolation) and every other draw against a probability: vaccine coverage, test sensitivity, transition and asymptomatic probabilities, tracing coverage. The engine draws each such decision through two hooks, `_draw_decision` and `_draw_below`, with defaults `rand(rng, Bernoulli(p)) == 1` and `rand(rng) < p`. The extension overloads them for a recording generator. With a stochastic triple as the probability it draws `rand(Bernoulli(p))` and keeps the draw. Contact tracing draws through `_draw_traced`, which defaults to `_draw_below`.

The rest of the run is a pure function of the seed, the parameters and the value of each decision. The alternative of a decision is therefore a rerun from the seed with that decision forced. Only the decision that differs from the original run is forced; the others are drawn again from the stream. The extension wraps this rerun in `propagate`, with the kept draws as its argument. The estimate is `derivative_contribution` of the result, as `derivative_estimate` takes it (the extension calls `stochastic_triple` to keep the outcome of the run as well).

Each draw is `Bernoulli(p)` with `p` a stochastic triple. A draw that came up 0 with `p' > 0` has the alternative 1 with weight `p' / (1 - p)`, and a draw that came up 1 with `p' < 0` has the alternative 0 with weight `-p' / p`. StochasticAD keeps one alternative per run, picked with probability proportional to its weight, and the estimate of a run is the change in the outcome under that alternative times the total weight. The estimator is unbiased for a parameter that acts only through such probabilities.

The checks are a pair with a known derivative (`-λ d exp(-λ d (1 - e))` for the probability that a leaky vaccine blocks each of the contacts of a Poisson process of rate `λ` over an infectious period `d`), the score-function estimator on a network, and a finite difference of the mean over many runs with common random numbers on homogeneous, network and household models, and under contact tracing.

### Keyed streams

`decision_gradient` runs on `CommonRandomNumbers`. The yes/no decisions of the race (a contact blocked by a risk, tracing, the take of a vaccine and its symptom protection) draw from `stream(rng, id, purpose)` keyed by their person or pair, and so does the contact draw of a pair. The original run and each alternative use the same uniforms.

### Parameters in the law of a time

A parameter in the law of a sampled time (a delay or a duration) is differentiated through the log-density of the draw, as the score-function estimator does. The estimate of a run gains the outcome times that score. The race compares times on their values, so a time that is itself a parameter raises an error through `_time_value`, as does a model on the count-level path.

### The window test for a kernel parameter

A parameter of a pair's contact kernel on a network reaches the race through `_contact_time`, which replaces the draw of a contact and its comparison with the end of the window. In a recording run it is the split described under "The weight of an alternative at a threshold": a Bernoulli decision with `p = −expm1(m · logccdf(kernel, w))` for a window of length `w` and a rate multiplier `m`, kept like the other decisions. The time given the decision comes from one uniform, on the log-survival scale. The replay of a flipped decision runs the same split with plain numbers. The time is kept as a number, so the race stays in `Float64` (`_time_of_type`). The pathwise term of the conditional draw is not estimated, so an outcome that reads a time gets no derivative through it.

The window of a contact ends at the earlier of the close of the infectious window and the earliest contact the member has already been offered (`best`), and the split is against `min(dt, best)`. The extension keeps, for each person, the derivative of their infection time (`rec.tangent`), which is that of the contact that infected them. A window ending at `best` moves with it. The derivative enters `p` as a triple, so `p'` includes the movement of the threshold. The derivative of the contact time given the decision is kept for the next window. A run that meets its first triple after a pair without one is run again with the split on from the start.

`_propose!` compares a proposal with both `dt` and `best`. The proposal is accepted when `T < dt` and `T < best`, which is the event `T < m` with `m = min(dt, best)`. The split is one comparison against `m`, with one Bernoulli draw and one uniform.

A risk that starts or ends at a time (`_constant_threshold`) is compared with the contact time at the point of infection. The comparison is settled, whatever the parameter, when the time is at or after the end of every window of the infector, which is where an isolation with no release closes the window. Any other such risk raises an error.

The estimator is unbiased for outcomes that depend on the run only through who is infected. The checks with known answers are the pair (`d exp(−λ d)`), a path network (`1 + Σ q^k` over the distance `k`) and two seeds competing for a third person (`θ/(θ + 1) (1 − exp(−(θ + 1) d))`, the probability that the first contact is from the faster seed and inside the period). A ring with chords, so with cycles, is checked against a finite difference, with and without a cap on cases and an isolation that closes the window.

Against the score-function estimator on a ring of 150 people with chords and a final size outcome, the estimates agree. The standard error of this estimator is about 1.7 to 1.9 times larger over the same number of runs, which take two to three times as long. It applies where the score function does not, such as with `max_cases`.

### The isolation delay

The delay of an isolation, which decides whether a contact comes before the end of the infectious period of a case, is differentiated pathwise where the race can do it exactly. That is a `NetworkProcess` with a single intervention, an `Isolation` with no release, no leak and a delay that is a distribution. The extension keeps the start of the isolation as a law (`_isolation_delay`) and never draws it. Each contact of the case is a decision with the probability that the isolation starts after it, given the earlier contacts: the start is known to lie in `[lower, upper)`, and the decision narrows that interval. The probability is a ratio of survival functions of the delay law. The estimator is checked on a pair with a known answer and against a finite difference on rings of 40, 160 and 640 nodes.

Once the run is over, the start is drawn from the delay law truncated to that interval and recorded as a plain number. An outcome that reads the isolation sees a value from the right law but gets no derivative through it. Other delays, and a delay in a model with other interventions, keep the score estimate.

### Refused

For a kernel parameter, an `ArgumentError` refuses the cases where the estimate would be biased:

- a risk that starts or ends at a time inside the infectious window (an isolation or quarantine that lapses; one that ends the window is allowed);
- contact tracing, ring vaccination or a capacity limit;
- a `Scheduled` window;
- a vaccine that is not in force from time zero (a later `eligibility_time`, a `delay_to_immunity`, waning or an end to protection);
- a finite time horizon;
- a contact drawn again after it was blocked (`_time_at_log_survival`).

A rate or kernel parameter on any process other than a `NetworkProcess`, including a `RoutedNetwork` and a `HouseholdProcess`, is refused (`_check_process`). A time that is itself a parameter and a model on the count-level path are refused as above.

## The weight of an alternative at a threshold on a continuous time

A comparison `T < c` of a time `T` with law `F(·; θ)` against a threshold `c` already realised in the run (`dt`, the earliest incumbent proposal `best`, or the start of an isolation) is split into a discrete draw and a continuous draw. With `p = F(c; θ)`, a function of `θ` through both the law of `T` and `c`:

1. Draw the decision `D ~ Bernoulli(p)`.
2. Draw `T` given `D` by inverting the conditional CDF with a second uniform `V`, on the log-survival scale.

Then `E[g] = p E[g | D = 1] + (1 − p) E[g | D = 0]`, so

```
d E[g] / dθ = p' (E[g | D = 1] − E[g | D = 0]) + p d E[g | D = 1] / dθ + (1 − p) d E[g | D = 0] / dθ.
```

StochasticAD's Bernoulli gives the first term. The last two terms are the pathwise derivatives of the conditional draws, held in the dual part of the triple. This holds for a threshold that is continuous in `θ`, which includes `min(dt, best)`.

With `ℓ = logccdf(F, c)`, so that `1 − p = exp(ℓ)`:

- `D = 1` (the contact is before `c`) has probability `p = −expm1(ℓ)`, and `D = 0` has probability `exp(ℓ)`.
- Given `D = 0`, `T = invlogccdf(F, ℓ + log V)`.
- Given `D = 1`, `T = invlogccdf(F, log1p(V expm1(ℓ)))`.
- The weights are `p' / (1 − p) = −ℓ'` for the alternative `D = 1`, and `−p' / p = ℓ' exp(ℓ) / (−expm1(ℓ))` for the alternative `D = 0`.

`log1p` and `expm1` keep the split precise as `p` approaches 1. The law needs a `logccdf` and an `invlogccdf` (or a `cdf` and a `quantile`) that are differentiable in the parameters, as the exponential and Weibull laws have.

### Which comparisons belong to a draw

The comparison belongs to the quantity realised later in the run, and the argument above holds for it conditional on everything realised before. A proposal compared with `best` or `dt` uses the CDF of the proposal. A timed risk compared with a contact time uses the CDF of the contact.

A comparison of two quantities that are both already realised has no draw to attach a weight to. When the outcome changes as one of two earlier draws crosses the other, the estimator misses that part of the derivative. The comparisons of this kind are:

- The order of events in the event queue, which is ordered on the original value of each time. These places are a capacity wrapper that admits traces first come, first served, the offer and ring state of contact tracing (`_trace_offered`, `_ring_remaining`, `_ring_propagated`), and the `not_before` bound on a trace.
- A comparison of two times fixed by earlier draws, such as the start of an isolation against the end of a window set at the same step.
- A comparison of a time with an atom, such as a fixed delay against a fixed generation time.

The engine refuses these for a kernel parameter, as listed under "Refused".

### Checks with known answers

Each check has a closed form and tests a different part of the estimator. All use exponential laws, and each estimate must match the exact value within the Monte Carlo error.

- The Bernoulli term. On a `HomogeneousProcess` with a fixed infectious window of length `d`, a single seed makes at least one contact with probability `1 − exp(−λ d)`, with derivative `d exp(−λ d)` in `λ`.
- The comparison with `best`. For an earlier proposal `T₂` with rate `λ₂` and a later proposal `T₁` with rate `λ₁`, `P(T₁ < T₂) = λ₁ / (λ₁ + λ₂)`, with derivatives `λ₂ / (λ₁ + λ₂)²` in `λ₁` and `−λ₁ / (λ₁ + λ₂)²` in `λ₂`.
- The single split against `min(d, T₂)`. `P(T₁ < min(d, T₂)) = λ₁ / (λ₁ + λ₂) (1 − exp(−(λ₁ + λ₂) d))`.

## Discrete decisions in the race

The race makes four discrete decisions:

1. Which proposal is the earliest for a member. `_propose!` compares `t < best[k]`, and `_Event` orders by `isless` on its time.
2. Whether a contact falls inside the infectious window. `_draw_next_contact` returns the draw only when `nxt > dt`, and otherwise `Inf`.
3. Whether a composed risk blocks the contact. `_proposal_blocked` evaluates the model's `transmission_risks` and the interventions' `competing_risk` at the proposed time. A probability risk is a comparison of a uniform draw with a probability, and a timed risk (isolation, quarantine) compares the contact time with the time the risk starts.
4. Which people are seeded. `seed!` picks `n_initial` nodes or households. This does not depend on a model parameter.

Decision 3 for probability risks, decision 3 for the isolation delay as a timed risk, and decisions 1 and 2 for a kernel parameter on a `NetworkProcess` with the refusals above, are implemented. A kernel parameter together with tracing, ring vaccination or a capacity limit, a rate parameter on other processes, and the other timed risks are refused. The tracing replay and the items under "Planned" are the only parts still planned.

## Planned

Nothing in this section is built; the implemented parts of tracing (coverage and the delay) are noted only for context. Each item is refused today with an `ArgumentError`, or falls back to the score-function estimate.

### Contact tracing with a kernel parameter

Tracing adds three decisions to the race, all made in `trace_contacts!` and the actions it admits:

1. Whether a contact is traced. `traces` compares a uniform draw with the tracing probability. This is implemented: `traces` returns the integer draw, which the engine tests with `iszero`.
2. When the tracing happens. The trace time is the trigger time plus a sampled delay, and it is compared with other times: the contact's infection time, its own transmission times and `not_before`. Only the delay is differentiated today, by the score function.
3. Whether a traced contact is isolated before they transmit. A quarantine or isolation action starts at the trace time and enters the contact's `competing_risk` as a timed risk, compared with the contact time.

To differentiate a kernel parameter under tracing, an alternative that changes a time changes the state that tracing reads, so the replay has to re-run tracing as well as the proposals. For every person whose infection, infector or tracing differs from the original run, the replay would:

- re-run `trace_contacts!` for that person's infector with the new contacts and times, drawing the tracing uniform and the delay from the same stream as before, keyed by the pair and the attempt;
- re-apply the intervention actions that tracing admits, and with them the capacity wrappers, covering every trace admitted after the first changed one;
- recompute the competing risks, and with them the proposals, of the people whose isolation or quarantine time moved, then continue with anyone they would have infected.

The record of offers (`_trace_offered`) and ring state (`_ring_remaining`, `_ring_propagated`) would need a copy for each alternative, as would the event queue.

The score-function estimator does not apply under tracing, so the reference would be a finite difference of the mean outcome over many runs with common random numbers on a small network with tracing, repeated with a capacity limit, where the replay of later traces matters.

### Bounded replay

The replay starts from the decision that flipped and re-processes only the members whose earliest proposal it changes. The pairwise likelihood work (#1373) has the same dependency structure and could share the set of affected members. Today `propagate` reruns the whole simulation from the seed.

### Event queue and the other keyed decisions

The event queue holds `(time, member, ref)` and compares times. Its entries would become the `StochasticTriple` of StochasticAD, ordered on the original value, so that the comparison of two realised times could carry a weight. Radix heap use is limited to `Float64` times (`_radix_capable`), so triples stay on the binary heap, as dual numbers do. Keying every remaining yes/no decision by person or pair is tracked in #1505.

### Routed networks

On a `RoutedNetwork` a pair can meet by several routes, each with its own kernel, window and cuts. The decisions are the same, but they are made per route and per pair:

- Each route proposes its own contact time for the pair. Decision 1 therefore compares proposals across routes as well as across members, and the proposal from each route would record the route in the event queue triple, giving the event `(time, member, ref, route)`.
- Decision 2 uses the window of the route, which opens at its own `from` state and closes at the earliest of its `until` states, so a window edge that depends on the time of another state is a comparison of two differentiable times.
- Decision 3 applies a risk only on the routes it reaches. `risk_applies` lets isolation and quarantine cut every route unless `OnRoutes` narrows them.
- Tracing names a contact with the highest `traceable` probability among the routes that reach them. The tracing draw is therefore one per pair and not one per route.

Which route infects a person is recorded as `:infection_route`, and it fixes which windows and cuts apply to that person afterwards. The replay would take it from the alternative rather than the original run. Shared random numbers would be keyed by the pair, the route and the proposal number.

### Benchmark and targets

Derivatives of the containment probability and the final size would be taken with respect to the isolation delay, the tracing coverage and the vaccine protection, each compared with a finite difference of the mean over common random numbers. The window and a timed risk are also checked on a pair with a closed form: an exponential contact time of mean `g` and an exponential infectious period or isolation delay of mean `θ` give an infection probability of `θ / (θ + g)`. Sigmoid relaxations of the comparison are biased and belong in the benchmark as a baseline.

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
