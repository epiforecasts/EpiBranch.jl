"""
    FixedPopulationProcess <: TransmissionModel

Supertype for a process over a fixed, enumerated population whose race runs on
`sellke_race!` with one infectiousness window per host: `HomogeneousProcess`,
`MixingProcess`, `NetworkProcess` and `HouseholdProcess` subtype it, and so can
a structure written outside the package. It supplies the defaults those four
share:

- [`honours_termination_controls`](@ref EpiBranch.honours_termination_controls)
  is `false`, so the `max_cases` and `max_generations` keyword defaults are not
  applied and a run goes to extinction or `max_time`;
- [`validate_process_windows`](@ref EpiBranch.validate_process_windows) warns
  when the window's `until` states miss a terminal state of the progression;
- [`infection_layer_columns`](@ref EpiBranch.infection_layer_columns) reads the
  window from [`process_window`](@ref EpiBranch.process_window);
- [`supports_initial_cases`](@ref EpiBranch.supports_initial_cases) is `true`,
  because every host has a stable id, and
  [`validate_initial_cases`](@ref EpiBranch.validate_initial_cases) checks the
  ids against [`host_count`](@ref EpiBranch.host_count). A structure's race must
  seed the chosen hosts with [`seed_initial_cases!`](@ref EpiBranch.seed_initial_cases!).

A subtype with a field `window`, an [`InfectiousWindow`](@ref EpiBranch.InfectiousWindow),
needs nothing else. One that names them differently, or builds its
window another way, extends `process_window`.
"""
abstract type FixedPopulationProcess <: TransmissionModel end

honours_termination_controls(::FixedPopulationProcess) = false

supports_initial_cases(::FixedPopulationProcess) = true

"""
    host_count(process::FixedPopulationProcess) -> Int

The number of hosts of `process`, which the ids of `initial_cases` are checked
against. The default reads [`population_size`](@ref EpiBranch.population_size);
a structure whose `population_size` is not a number defines this.
"""
host_count(process::FixedPopulationProcess) = _host_count(population_size(process), process)
_host_count(n::Integer, process) = Int(n)
function _host_count(::Any, process)
    throw(
        ArgumentError(
            "$(nameof(typeof(process))) needs a method of `EpiBranch.host_count` " *
                "to check initial_cases"
        )
    )
end

function validate_initial_cases(process::FixedPopulationProcess, opts::SimOpts)
    opts.initial_cases === nothing && return nothing
    return validate_initial_case_ids(opts, host_count(process))
end

"""
    process_window(process::FixedPopulationProcess) -> (from, until)

The state at which a host's infectious window opens (`nothing` to derive it from
the progression) and the tuple of states that close it. The default reads the
field `window` of `process`.
"""
process_window(process::FixedPopulationProcess) = (process.window.from, process.window.until)

"""
    InfectiousWindow(from, until)

When an infectious window opens and closes: `from` is the state it opens at, or
`nothing` to derive it from the progression with
[`resolved_from`](@ref EpiBranch.resolved_from), and `until` the states, any of
which closes it.

`HomogeneousProcess`, `MixingProcess`, `NetworkProcess` and `HouseholdProcess`
default `until` to `(:recovered, :died, :isolated)`, so that a recovery, a death or
an isolation ends transmission without the caller listing them. A
[`RouteWindow`](@ref) defaults to `()`, because each route names the states
that end it and an unnamed route stays open until removal.
"""
struct InfectiousWindow{N}
    from::Union{Symbol, Nothing}
    until::NTuple{N, Symbol}
end
InfectiousWindow(from, until) = InfectiousWindow(from, map(Symbol, Tuple(until)))

"""
    resolved_from(window, progression) -> Symbol

The state the infectious window opens at: `from` when it is a `Symbol`, otherwise
[`infectious_from`](@ref EpiBranch.infectious_from) of `progression`. `window` is
a `Symbol` or `nothing`, an [`InfectiousWindow`](@ref EpiBranch.InfectiousWindow),
or a [`FixedPopulationProcess`](@ref EpiBranch.FixedPopulationProcess), whose
window comes from [`process_window`](@ref EpiBranch.process_window).
"""
resolved_from(from::Union{Symbol, Nothing}, progression) = something(from, infectious_from(progression))
resolved_from(w::InfectiousWindow, progression) = resolved_from(w.from, progression)
resolved_from(process::FixedPopulationProcess, progression) =
    resolved_from(process_window(process)[1], progression)

function validate_process_windows(process::FixedPopulationProcess, progression)
    from, until = process_window(process)
    return warn_uncovered_terminal_states(until, progression; from)
end
