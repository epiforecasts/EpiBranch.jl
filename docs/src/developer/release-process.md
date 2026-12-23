# Release process

EpiBranch is released from `main` through the General registry. It is the only package in the repository.

## Releasing EpiBranch

1. Open a release pull request that sets the version in every place it is written, and folds the changelog fragments into `CHANGELOG.md` with `task changelog-release -- X.Y.Z`. This deletes the fragments; apply the `no changelog` label to the pull request. The places are:
   - `version` in `Project.toml`.
   - `version` and `date-released` in `CITATION.cff`. A test compares `version` with `Project.toml`.
   - The `[X.Y.Z]` reference link at the end of `CHANGELOG.md`, which the changelog task adds, so that the version heading renders as a link.
2. Merge it. Comment `/register` on any issue or pull request, or run the
   Register workflow from the Actions tab. The workflow posts
   `@JuliaRegistrator register` on the head of `main`. JuliaRegistrator opens
   the registry pull request. Once it merges, TagBot creates the GitHub
   release.

## What may change in a release

Exported names follow semantic versioning. Public but unexported engine helpers may change in a 0.x minor release.

## Release notes

`CHANGELOG.md` holds the folded entries. The GitHub release that TagBot creates
has a diff link to the previous tag, the merged pull requests and closed issues
since it, plus the release notes posted with the registration.

The register workflow posts the lines after `/register` as the `Release notes:` block of the Registrator comment. A comment with no further lines gets a paragraph linking `CHANGELOG.md`. The General registry refuses a breaking version (a minor bump while the major version is 0) unless its notes mention "breaking" or "changelog".

## After the release

Once the release is on the General registry, change the default `revision` in `scripts/check_installation.jl` and in the `workflow_dispatch` input of `.github/workflows/installation.yml` to the new tag. Neither is compared with `Project.toml`.
