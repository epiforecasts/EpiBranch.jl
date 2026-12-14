# ── Progression likelihood ────────────────────────────────────────────
#
# The natural-history counterpart to `pairwise_surv_loglik`: the
# log-likelihood of a case's clinical timeline (onset given infection,
# reporting given onset, and so on) under a `ModelSpec`'s `progression`,
# rather than the infection layer the pairwise likelihood evaluates. Together
# they give the log-density of the full augmented data for a simulated or
# hand-built outbreak; see the design notes in `docs/src/design.md`.

"""
    progression_loglik(spec::ModelSpec, individuals; followup_end = Inf, truncated = false) -> Float64

The log-likelihood of the cases' clinical timelines under the steps of the
model's `progression` (reporting, hospitalisation, death or recovery, each
measured from the time it starts from). Use it to estimate the delays in
those steps, such as a reporting delay, from a line list with event times.
An incubation period drawn by [`clinical_presentation`](@ref) is not
included unless onset is itself a step of the progression.

`individuals` is a vector of [`Individual`](@ref) or a [`SimulationState`](@ref)
from [`simulate`](@ref), or a hand-built equivalent holding the times each
progression step records. People exposed but never infected add
nothing. The result is the sum over cases and steps of
[`transition_loglik`](@ref EpiBranch.transition_loglik).

`followup_end` is the end of follow-up. A step that has not happened by then
(whether it was drawn to occur later, or not to occur at all) is treated as
censored: the probability that it had not happened by `followup_end`, in place
of a density. This matters when infection times are imputed, because a case
infected shortly before the cut-off may have no onset or report yet. By
default, steps that did happen enter with their plain density, without
conditioning on having happened before `followup_end`. That is the right
likelihood when every case infected by then is in the data, with its later
steps still to come censored, as above.

Set `truncated = true` when cases enter the data because a step happened by
`followup_end`, for example a line list of cases selected by the date they were
reported. Each observed [`Reporting`](@ref), [`Hospitalisation`](@ref) or
non-terminal [`Transition`](@ref) is then evaluated as its delay density divided
by the probability that the delay is at most `followup_end` minus its start
time. Fitting a delay to such a line list without this is biased
towards short delays, because long delays are cut off. The correction applies
only to observed steps. All cases must be selected on that step, and the
censored form must not be used for the same step. [`Recovery`](@ref),
[`Death`](@ref) and terminal transitions compete with other outcomes and are
evaluated as before. A custom [`transition_loglik`](@ref EpiBranch.transition_loglik)
method needs a `followup_end` keyword to be used with a finite `followup_end`,
and a `truncated` keyword to be used with `truncated = true`.

A line list holds only the outcome that happened. With competing outcomes
such as [`Death`](@ref) and [`Recovery`](@ref), a case that has an `:outcome`
and `:outcome_time` counts as the other outcome not having happened by then,
whether or not a candidate time for it is recorded: `p f_D(t) S_R(t)` for a
death at `t`, and `f_R(t) (1 - p + p S_D(t))` for a recovery.

An `:outcome` that ends the clinical course ([`ends_clinical_course`](@ref))
caps later events of other steps at the outcome time. Simulation records this
as `:outcome_ends_course`. For an individual with an `:outcome` but no such
key, the likelihood derives it from the terminal step whose `terminal_target`
is the outcome, for that evaluation only, and leaves the individual unchanged.

It covers natural history only. Who infected whom and when is the transmission
part, evaluated by [`pairwise_surv_loglik`](@ref); add the two for the full
log-likelihood of an outbreak with known infection times. Neither includes an
observation model.

# Examples

```julia
using EpiBranch, Distributions, StableRNGs

progression = [
    Reporting(delay = LogNormal(1.0, 0.3)),
    Recovery(delay = LogNormal(2.0, 0.4)),
]
spec = ModelSpec(
    BranchingProcess(Poisson(2.0), Exponential(5.0));
    progression = progression,
    attributes = clinical_presentation(incubation_period = LogNormal(1.5, 0.5))
)
state = simulate(spec; max_cases = 100, rng = StableRNG(1))
progression_loglik(spec, state)
```
"""
function progression_loglik(
        spec::ModelSpec, individuals::AbstractVector{<:Individual};
        followup_end::Real = Inf, truncated::Bool = false
    )
    isnan(followup_end) && throw(ArgumentError("followup_end must not be NaN"))
    ll = 0.0
    for ind in individuals
        is_infected(ind) || continue
        derived = _derive_outcome_ends_course!(spec, ind)
        try
            for t in spec.progression
                # Only the keyword form is passed `followup_end`, so a custom
                # `transition_loglik` without the keyword still works when there
                # is no follow-up end.
                ll += if truncated
                    transition_loglik(t, ind; followup_end = followup_end, truncated = true)
                elseif isinf(followup_end)
                    transition_loglik(t, ind)
                else
                    transition_loglik(t, ind; followup_end = followup_end)
                end
            end
        finally
            derived && delete!(ind.state, :outcome_ends_course)
        end
    end
    return ll
end

# A hand-built or line-list individual has `:outcome` but lacks the
# `:outcome_ends_course` that simulation records. Set it from the terminal step
# whose `terminal_target` is the outcome for the duration of one evaluation, and
# report whether it did, so the caller removes it: the flag depends on the
# spec, and a stored one would carry over to the next spec evaluated.
function _derive_outcome_ends_course!(spec::ModelSpec, individual)
    state = individual.state
    haskey(state, :outcome) && !haskey(state, :outcome_ends_course) || return false
    outcome = state[:outcome]
    state[:outcome_ends_course] = any(spec.progression) do t
        is_terminal(t) && terminal_target(t) == outcome && ends_clinical_course(t)
    end
    return true
end

function progression_loglik(spec::ModelSpec, state::SimulationState; kwargs...)
    return progression_loglik(spec, individuals(state); kwargs...)
end
