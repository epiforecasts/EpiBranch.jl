# Household reproduction number

A household model describes what happens inside a household. Spread *between*
households is a branching process of its own, in which the unit is a whole
household: an infected household infects other households through its members'
contacts in the community. Its reproduction number is the **household
reproduction number R\***: the mean number of other households that one
infected household infects. An epidemic of households can grow only if
R\* > 1. R\* is not the same as the individual reproduction number, because
it counts the community infections made by everyone infected in the
household.

The examples use the household model from [Household models](households.md):

```@example household_reproduction
using EpiBranch
using Distributions
using StableRNGs

model = ModelSpec(HouseholdProcess(fill(4, 300), Weibull(1.5, 3.0));
    progression = [Transition(:recovered; from = :infection, delay = 6.0, terminal = true)])
nothing # hide
```

[`household_offspring`](@ref) gives the distribution of the number of other
households one infected household infects. It needs one number that the
household model does not have:

- `global_rate`: the rate, per day, at which an infectious person makes
  infecting contacts with people outside their household.

Early in an epidemic, each such contact reaches a susceptible person in a
household with no infection yet. The number of households one household
infects is then Poisson, with mean `global_rate` times the total number of
person-days that its members are infectious. That total varies from one
household to the next, because the outbreak within the household is random.

```@example household_reproduction
offspring = household_offspring(model; global_rate = 0.1, rng = StableRNG(5))
reproduction_number(offspring)
```

With 0.1 infecting community contacts per day, each infected person makes on
average 0.6 over their 6 infectious days. Most of the household is infected,
which makes R\* several times larger than that.

The distribution itself is a `Distributions.jl` distribution, so it can be
plotted, sampled, or used as the offspring distribution of a
[`BranchingProcess`](@ref) to simulate chains of infected households. Here are
the probabilities that an infected household infects 0, 1 or 2 others:

```@example household_reproduction
law = household_offspring_law(offspring)
(pdf(law, 0), pdf(law, 1), pdf(law, 2))
```

!!! warning "The early phase of an epidemic only"
    R\* assumes that every community contact reaches a household with no
    infection yet. This holds while infected households are a small share of
    the total. The supply of uninfected households never runs out. The model
    therefore covers the early phase: R\*, and the probability that a single
    introduction dies out. It cannot give the peak of the epidemic or its
    final size in the whole population, which need a finite number of
    households that can run out.

## Households of different sizes

With households of different sizes, this is a multi-type branching process in
which a household's type is its size. A community contact reaches a *person*,
and with them their household. Larger households are therefore reached more
often than their share of households would suggest (size-biased sampling).
They then go on to infect more households, because more of their members are
infected. Both effects are in the result:

```@example household_reproduction
mixed = ModelSpec(HouseholdProcess([fill(2, 400); fill(5, 200)], Weibull(1.5, 12.0));
    progression = [Transition(:recovered; from = :infection, delay = 6.0,
        terminal = true)])
sized = household_offspring(mixed; global_rate = 0.1, rng = StableRNG(6))
(sizes = sized.sizes, mixing = sized.mixing, means = sized.means)
```

For each household type:

- `sizes` is the household size;
- `mixing` is the probability that a community contact lands in a household of
  that type;
- `means` is the mean number of other households that a household of that type
  infects.

Here 400 households have two people and 200 have five, and the contact
interval is slower (Weibull scale 12 days, a mean of about 11 days), and not
every housemate is infected. Two-person households are two thirds of the
households but hold under half of the people. Community contacts reach them
less than half the time, and each five-person household infects more others.

[`extinction_probability`](@ref) answers the question most often asked of a
household model: if one household is infected, how likely is it that
transmission dies out without an epidemic? It gives one probability per type
of the first household, since only the first household's type is not set by
who community contacts reach.

```@example household_reproduction
extinction_probability(sized)
```

Introductions into larger households are less likely to die out.

## Comparing with a multi-type branching process

The same process can be written as a multi-type [`BranchingProcess`](@ref)
through its mean offspring matrix: entry `(i, j)` is the expected number of
households of type `i` infected by one household of type `j`. A household's
type sets how many households it infects, and the mixing probabilities set
which types those are, whatever the infecting household's type. Each entry is
therefore the mixing probability of type `i` times the mean of type `j`:

```@example household_reproduction
M = sized.mixing * sized.means'   # (i, j) entry: mixing[i] * means[j]
# Poisson offspring with the mean the matrix gives; the time between infected
# households has mean 5 days, which R* and the extinction probability do not
# depend on
household_bp = BranchingProcess(M, R -> Poisson(R), Exponential(5.0))
(exact = reproduction_number(sized), multitype = reproduction_number(household_bp))
```

R\* agrees, because it depends only on the means. The extinction probability
depends on the whole offspring distribution, and here the multi-type process
assumes a Poisson number of households infected. The household model uses the
exact distribution, which is not Poisson:

```@example household_reproduction
(exact = extinction_probability(sized),
    poisson_approximation = extinction_probability(household_bp))
```

Take R\* from either, and the extinction probability from
[`household_offspring`](@ref).

## Households that differ in composition

If transmission differs between people, two households of the same size need
not behave alike. The contact-interval distribution can then be a function of
the infector's and the susceptible person's numbers, `(infector, susceptible)
-> Distribution`. The offspring distribution is built from the model's own
households, each started from a member picked at random. Households whose
contact-interval distributions are the same for every pair of members count as
one type.

In this example every third household transmits faster than the rest, giving
two types of each size. First, record which household each person lives in:

```@example household_reproduction
sizes = [fill(2, 400); fill(5, 200)]   # 400 two-person and 200 five-person households

household_of = Int[]                   # household_of[i] is person i's household
for (h, n) in enumerate(sizes)         # h counts households, n is their size
    append!(household_of, fill(h, n))
end
```

Next, mark the fast households and write the contact-interval distribution as
a function of the infector and the susceptible person. The mean contact
interval is about 3.6 days in a fast household (Weibull scale 4) and about 11
days otherwise (scale 12):

```@example household_reproduction
fast_household = [h % 3 == 0 for h in eachindex(sizes)]   # every third household

function contact_interval(infector, susceptible)
    if fast_household[household_of[infector]]
        return Weibull(1.5, 4.0)
    else
        return Weibull(1.5, 12.0)
    end
end
nothing # hide
```

Finally, build the model and the offspring distribution as before:

```@example household_reproduction
covariate = ModelSpec(HouseholdProcess(sizes, contact_interval);
    progression = [Transition(:recovered; from = :infection, delay = 6.0,
        terminal = true)])
typed = household_offspring(covariate; global_rate = 0.1, rng = StableRNG(8))
(sizes = typed.sizes, mixing = typed.mixing, means = typed.means)
```

Each size now appears twice, once for slow and once for fast households. The
fast households infect more others.

## Interventions and R\*

Interventions apply here too. Isolating a case for good
(`duration = Inf`) ends their infectious period early. That reduces both the housemates they infect and their community
contacts, and lowers R\*. Here every case isolates after a delay with a mean
of 1 day from symptom onset, which comes 1 day after infection. `AllCases()`
makes every case eligible for a test result; the default isolates only cases with
symptoms, which needs a [`clinical_presentation`](@ref). Isolation is timed from
onset, so a case without symptoms is not isolated under either rule.

```@example household_reproduction
isolated = ModelSpec(HouseholdProcess(fill(4, 300), Weibull(1.5, 3.0));
    progression = [Transition(:onset; from = :infection, delay = 1.0),
        Transition(:recovered; from = :infection, delay = 6.0, terminal = true)],
    interventions = [Isolation(delay = Exponential(1.0),
        eligibility = AllCases(), duration = Inf)])
(without_isolation = reproduction_number(offspring),
    with_isolation = reproduction_number(household_offspring(isolated;
        global_rate = 0.1, rng = StableRNG(7))))
```

Isolation brings R\* below 1. As the warning on [Household models](households.md) says,
isolation here also stops transmission to housemates.

[`ContactTracing`](@ref) (see [Isolation and contact tracing](interventions.md)) also works on
a household model, where a case's contacts are their housemates. Each
housemate is traced separately, with the same probability and delay as any
other contact. Tracing does not reach a whole household at once.

!!! warning "Limits on interventions in households"
    - Mass vaccination doses every household member before the race starts,
      and can be capacity-limited like ring and group vaccination. When a
      model has an intervention that the household model cannot apply,
      `simulate` warns and runs as if that intervention were absent.
    - Ring vaccination with an `eligibility_window` set vaccinates a contact
      not yet exposed as though the window were open, since their infection
      time is not yet known, and withdraws the dose once their infection
      settles if the window turns out not to cover it.
    - Forward tracing can reach the housemates who had not been infected by the
      time the case was. Housemates infected before the case, including the
      case's own infector, are reached only by [`SourceTracing`](@ref).
    - `household_offspring` does not accept an intervention wrapped in
      `Scheduled`. To see what switching a policy on does, compute R\* once
      without the intervention and once with it in place from the start.

## The outbreak within one household

[`household_final_size`](@ref) gives the exact distribution of how many
members of a household are infected in the end. Its arguments are the
household size, the contact-interval distribution and the infectious period in
days:

```@example household_reproduction
d = household_final_size(4, Weibull(1.5, 12.0), 6.0)
(mean_infected = mean(d), probability_all_four = pdf(d, 4))
```

With this slow contact interval, an outbreak that starts with one case in a
household of four infects on average about half of the household, and infects
all four in about one household in five.

## Check: households of one

In a household of one, the number of households infected is just that one
case's community contacts, and the model reduces to an ordinary branching
process. With a fixed 6-day infectious period, those contacts arrive at a
constant rate and their number should be Poisson:

```@example household_reproduction
lone = ModelSpec(HouseholdProcess(fill(1, 1), Exponential(1.0));
    progression = [Transition(:recovered; from = :infection, delay = 6.0,
        terminal = true)])
lone_law = household_offspring_law(household_offspring(lone; global_rate = 0.1,
    rng = StableRNG(9)))
R_lone = mean(lone_law)
# largest difference from a Poisson distribution with the same mean
maximum(abs(pdf(lone_law, k) - pdf(Poisson(R_lone), k)) for k in support(lone_law))
```

The difference is tiny. It is not exactly zero because the distribution is
stored as a table of probabilities cut off at a maximum number of households.
The total number of households infected in the chain then follows the Borel
distribution, the standard chain-size distribution for Poisson offspring:

```@example household_reproduction
chain_size_distribution(BranchingProcess(Poisson(R_lone)))
```

With an exponentially distributed infectious period, the number of contacts is
geometric instead: a negative binomial with dispersion k = 1. The chain size
then follows a Gamma-Borel distribution. `NegBin(R, k)` is the negative
binomial with mean R and dispersion k:

```@example household_reproduction
lone_exp = ModelSpec(HouseholdProcess(fill(1, 1), Exponential(1.0));
    progression = [Transition(:recovered; from = :infection,
        delay = Exponential(6.0), terminal = true)])
R_lone_exp = reproduction_number(household_offspring(lone_exp; global_rate = 0.1,
    rng = StableRNG(9)))
chain_size_distribution(BranchingProcess(NegBin(R_lone_exp, 1.0)))
```

Larger households have no closed-form chain-size distribution, because the
number of households infected depends on the household's own final-size
distribution, which is not a standard one. [`chain_size_distribution`](@ref)
works only for Poisson and negative binomial offspring; use simulation for
chain sizes with larger households. [`reproduction_number`](@ref) and
[`extinction_probability`](@ref) work for any household size.

## Exact results and simulation noise

When the contact interval and the infectious period are both exponential and
there are no interventions, the offspring distribution is computed exactly.
Otherwise `household_offspring` simulates households of each size
(`n_samples`, 10,000 by default), and its results have Monte Carlo error. To
reduce it, increase `n_samples`; to make results reproducible, fix `rng`. With
a contact-interval distribution that depends on who lives in the household,
the whole model is simulated until at least `n_samples` households have run.

The model is the two-level mixing model of [Ball, Mollison and Scalia-Tomba
(1997)](https://doi.org/10.1214/aoap/1034625252), and R\* is their R\*. The
final size within a household comes from the recursion of [Ball
(1986)](https://doi.org/10.2307/1427301).
