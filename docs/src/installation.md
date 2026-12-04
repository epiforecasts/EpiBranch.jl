# Installation

## Before you start

Install Julia with [juliaup](https://julialang.org/install/), the official
installer. EpiBranch needs Julia 1.10 or later. Start Julia by typing `julia` in a terminal, or use an editor such as VS Code with the Julia extension.

Julia keeps the packages for each analysis in a project folder, much as
[renv](https://rstudio.github.io/renv/) does for R. The project records which
package versions you used in two files, `Project.toml` and `Manifest.toml`.
Keep them with your analysis so it can be rerun later with the same versions.

The first time you load EpiBranch, and the first time you call a function in a
new session, Julia compiles code, which can take from a few seconds to a minute.
Later calls in the same session run at full speed.

You do not need R to use EpiBranch. [Julia for R users](julia-for-r-users.md)
explains the syntax used in these pages.

## Installing EpiBranch

EpiBranch is in the General registry, Julia's equivalent of CRAN, but the
registered version is behind these pages. Install the development version from
GitHub for now. You load it with `using EpiBranch`, as you would
`library()` a package in R:

```julia
using Pkg
Pkg.activate("my-analysis")  # a project for this analysis, as above
Pkg.add(
    PackageSpec(url = "https://github.com/epiforecasts/EpiBranch.jl", rev = "main")
)
# The examples in these pages also use these
Pkg.add(["Distributions", "StableRNGs", "DataFrames"])

using EpiBranch
```

The network and household models are part of EpiBranch. A few later pages need more, such as Graphs to build a network from a graph object and Turing for the pages on fitting. The `using` lines at the top of a page name what
that page needs.

!!! warning "The registered version is older than these pages"
    The registered version (0.1.0) does not run the examples in these pages,
    which describe version 0.2. Setting how long isolation or quarantine lasts
    (`duration`), for example, fails with an error. The block above installs
    the development version from GitHub for that reason;
    `Pkg.add("EpiBranch")` would fetch 0.1.0.
