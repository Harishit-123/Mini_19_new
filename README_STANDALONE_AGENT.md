# Mini_19 agent architecture notes

The agent runs with the configured Gemini client. Tool proposals pass through
`SecurityInterceptor`; registered local tools are not mislabeled as external
content, while web search and fetched page results are screened before they
are included in the next model request.

Stage 1 uses the pinned public external-content corpus described in
`data/processed/stage1_public_v2/README.md`. Its threshold is selected from
validation data under a false-positive-rate limit. This is a benchmark result,
not a guarantee for arbitrary live pages.

Synthetic Stage 2 training rows and artifacts have been removed. Stage 2 is a
separate action-risk policy using the provisional weighted formula documented
in `configs/project.yaml`; it is not a trained or empirically calibrated
model. No public dataset reviewed so far provides verified action-level
I/G/S/T/C values and ALLOW/REVIEW/BLOCK labels for this project.
