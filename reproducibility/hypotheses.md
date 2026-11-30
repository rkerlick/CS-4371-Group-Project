# Researcher-authored hypotheses

Ryan Kerlick independently developed these hypotheses before the hyperparameter sensitivity experiments. He supplied the wording to Codex on November 29, 2026, after all eight seed-0 sweep results were available and while the separate seed comparisons were still running. Codex transcribed them. See the [team audit](../AI_AUDIT.md).

- **H1** Increasing filter-q will reduce poison acceptance.
- **H2** Increasing filter-q will increase legitimate normal traffic rejection because some legitimate samples will appear too good to be true.
- **H3** Increasing filter-q will increase the held-out false alarm rate.
- **H4** An intermediate filter percentile will provide a better balance between poisoning resistance and legitimate traffic retention than the highest tested percentile.

The controlled sweep holds seed 0, the pretrained checkpoint, and the dataset split fixed. It pairs clean and poisoned runs with filtering off and at q=5, q=10, and q=20.
