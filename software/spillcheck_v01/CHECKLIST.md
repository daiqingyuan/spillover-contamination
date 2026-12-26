# Reporting decontaminated scores

What a report of a comparison after deletion states, so that every number can be read as the quantity
it estimates. The list follows the paragraph on practices in Section 10 of the paper.

1. **Exposure.** Which test units each model saw, the records that establish it (insertion logs, corpus
   search, documentation), and the units whose exposure stays undetermined.
2. **Relatives.** How related units were identified (paraphrases, translations, items of one template,
   minimal pairs, series of one source), and whether they were deleted as well.
3. **Quantity.** For each number, whether it estimates a direct effect (an audit), the inflation of the
   full benchmark or a score after deletion, with the direction of its bias.
4. **Comparison point.** The clean twin, sham control or reference model, with its training budget.
5. **Retained set.** The common set of retained units, the resampling unit (item, minimal pair, series or
   world), the number of draws, and whether both models share them.
6. **Tolerance.** The gap after deletion, its paired interval and `B_crit` for every comparison.
7. **Margin.** `B_t` or `B_unknown`, with the configurations, tasks and form of exposure on which it was
   calibrated, the evidence that the retained units were unexposed to both models and, where held-out
   models exist, how many of their spillovers fall in the calibrated range. Where deletion relied on a
   detector rather than a record, the share of missed exposure that the declaration absorbs,
   `(B_crit - B) / (M - B)`, with `M` the largest bias that a missed item can carry: the length of the
   score scale when one of the models is clean, twice that length otherwise (Proposition 7 of the paper).
8. **Declarations.** The rule applied (Algorithm 1 of the paper), the comparisons declared and those left
   unresolved.
9. **Registration.** What was fixed before which data, and every later change.

`spillcheck compare` prints items 5 to 8 and the evidence given for item 7; with `--json` it prints
them as JSON. Items 1 to 4 and 9 come from the evaluator's own records.
