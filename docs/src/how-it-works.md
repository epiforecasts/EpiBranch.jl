# How it works

This page shows the two ideas the rest of the documentation builds on: how a case infects others, and which parts make up a model.

## What happens to one case

A case draws a number of potential contacts from the offspring distribution: the people it would infect if nothing intervened. Each contact gets a time from the generation time distribution, counted from the case's own infection. Each contact is then infected unless something blocks it before that time: isolation or quarantine of the case, vaccination of the contact, a contact's reduced susceptibility or a finite population. The earliest blocker wins.

```@raw html
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 240" style="max-width: 480px; width: 100%; height: auto;" role="img" aria-labelledby="t1 d1" font-family="sans-serif" font-size="14">
  <title id="t1">Timeline for one index case</title>
  <desc id="d1">An index case infected at day 0 draws three potential contacts at days 3, 6 and 9. It is isolated at day 5. The day-3 contact is infected; the day-6 and day-9 contacts are blocked and kept as contacts.</desc>
  <g fill="none" stroke="currentColor" stroke-width="2">
    <line x1="40" y1="130" x2="450" y2="130"/>
    <line x1="40" y1="124" x2="40" y2="136"/>
    <line x1="160" y1="124" x2="160" y2="136"/>
    <line x1="280" y1="124" x2="280" y2="136"/>
    <line x1="400" y1="124" x2="400" y2="136"/>
    <circle cx="280" cy="130" r="8" stroke-dasharray="3 3"/>
    <circle cx="400" cy="130" r="8" stroke-dasharray="3 3"/>
  </g>
  <line x1="240" y1="100" x2="240" y2="195" stroke="currentColor" stroke-width="3"/>
  <circle cx="40" cy="130" r="7" fill="currentColor"/>
  <circle cx="160" cy="130" r="8" fill="currentColor"/>
  <g fill="currentColor" text-anchor="middle">
    <text x="40" y="154">0</text>
    <text x="160" y="154">3</text>
    <text x="240" y="154">5</text>
    <text x="280" y="154">6</text>
    <text x="400" y="154">9</text>
    <text x="245" y="178" opacity="0.7" font-size="12">days since the index case was infected</text>
    <text x="40" y="112">index case</text>
    <text x="160" y="52" font-weight="bold">contact 1</text>
    <text x="160" y="70">infected</text>
    <text x="305" y="52" font-weight="bold">contact 2</text>
    <text x="305" y="70">blocked, kept</text>
    <text x="400" y="86" font-weight="bold">contact 3</text>
    <text x="400" y="104">blocked, kept</text>
    <text x="240" y="216" font-weight="bold">isolation at day 5</text>
  </g>
</svg>
```

An index case draws three potential contacts, at days 3, 6 and 9 after its infection, and is isolated on day 5. The day-3 contact is infected. The other two are blocked by isolation, so the case has one secondary case. The two blocked contacts stay in the results as contacts who were not infected, with the time at which they would have been infected.

With no blockers in the model, every contact is infected, and the mean of the offspring distribution is R. The offspring distribution can then be analysed on its own, which is why extinction probabilities and chain-size distributions have exact results.

## The parts of a model

A [`ModelSpec`](@ref) holds one transmission model and up to four other parts. Only the transmission model is required.

```@raw html
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 370" style="max-width: 720px; width: 100%; height: auto;" role="img" aria-labelledby="t2 d2" font-family="sans-serif" font-size="14">
  <title id="t2">The parts of a model</title>
  <desc id="d2">The transmission model sits in the centre, as a branching process or one of the fixed-population models. Four boxes attach to it: attributes, progression, interventions and observation. Arrows lead out to simulate, exact results and loglikelihood.</desc>
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0 0L10 5L0 10z" fill="currentColor"/>
    </marker>
  </defs>
  <g fill="none" stroke="currentColor" stroke-width="2">
    <rect x="230" y="125" width="200" height="110" rx="8" stroke-width="3"/>
    <rect x="20" y="20" width="150" height="50" rx="8"/>
    <rect x="260" y="20" width="150" height="50" rx="8"/>
    <rect x="20" y="290" width="150" height="50" rx="8"/>
    <rect x="260" y="290" width="150" height="50" rx="8"/>
    <rect x="540" y="40" width="160" height="50" rx="8"/>
    <rect x="540" y="155" width="160" height="50" rx="8"/>
    <rect x="540" y="270" width="160" height="50" rx="8"/>
    <line x1="140" y1="70" x2="250" y2="125"/>
    <line x1="335" y1="70" x2="335" y2="125"/>
    <line x1="140" y1="290" x2="250" y2="235"/>
    <line x1="335" y1="290" x2="335" y2="235"/>
    <line x1="430" y1="160" x2="536" y2="68" marker-end="url(#arrow)"/>
    <line x1="430" y1="180" x2="536" y2="180" marker-end="url(#arrow)"/>
    <line x1="430" y1="200" x2="536" y2="292" marker-end="url(#arrow)"/>
  </g>
  <g fill="currentColor" text-anchor="middle">
    <text x="330" y="152" font-weight="bold">transmission model</text>
    <text x="330" y="174">BranchingProcess</text>
    <text x="330" y="194">HomogeneousProcess</text>
    <text x="330" y="214">household, network, mixing</text>
    <text x="95" y="50" font-family="monospace">attributes</text>
    <text x="335" y="50" font-family="monospace">progression</text>
    <text x="95" y="320" font-family="monospace">interventions</text>
    <text x="335" y="320">observation</text>
    <text x="620" y="70" font-family="monospace">simulate</text>
    <text x="620" y="185">exact results</text>
    <text x="620" y="300" font-family="monospace">loglikelihood</text>
  </g>
</svg>
```

- **Transmission model:** who could infect whom, and nothing else. The alternatives are a [`BranchingProcess`](@ref) and the fixed-population models (homogeneous, household, network and mixing).
- **`attributes`:** who the people are (age, incubation period, susceptibility, infectiousness).
- **`progression`:** the clinical course of each case, such as symptom onset, hospital admission, recovery or death.
- **`interventions`:** what is done about it, such as isolation, contact tracing and vaccination.
- **Observation:** how cases are seen, through per-case reporting, a case definition and chain-level recording.

The same model feeds three outputs. [`simulate`](@ref) runs it. Exact results, such as the extinction probability and chain-size distribution, are calculated from it where the offspring distribution allows. `loglikelihood` fits it to data. Each part can be replaced without changing the others.

See [Design](design.md) for how the parts depend on each other, and [Getting started](tutorials/getting-started.md) for a first model.
