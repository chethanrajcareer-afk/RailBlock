# Bundled synthetic dashboard results

These files are copies of previously generated local prototype outputs for the
fictional synthetic network. They let a fresh clone or cloud deployment show a
saved example without running the optimizer. They are historical snapshots,
not live railway data, and their full input and code provenance was not saved.
The sensitivity summary represents a separate historical experiment; it is
not a re-run or a guarantee that the displayed plan uses the selected weight.

The dashboard uses locally generated files from `outputs/` when an optimized
schedule is present. Otherwise it uses the bundled plan and risk data together.
The what-if page independently prefers its local sensitivity summary and falls
back to the bundled summary. Detailed diagnostics are not bundled.
