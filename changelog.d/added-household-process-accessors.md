`HouseholdProcess` gains `household_members`, `external_hazard` and
`obs_end` accessors, like the existing `household_sizes`. Code that works
with a process from outside the package no longer needs to reach into its
fields.
