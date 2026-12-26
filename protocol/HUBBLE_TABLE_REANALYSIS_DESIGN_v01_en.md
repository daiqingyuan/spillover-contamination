# Re-analysis of the public Hubble evaluation table in the terms of this study (stage 1): design v01

English text of the design; the working text in Chinese is protocol/HUBBLE_TABLE_REANALYSIS_DESIGN_DRAFT_v02.md. When this design was written and fixed, no value of the evaluation table had been read for this study and no model had been run. The values are opened only after the registration of this design.

## 1. Question

Hubble (arXiv:2510.19811) pretrained pairs of language models from scratch: a standard model on a corpus, and a perturbed model on the same corpus with test items inserted at randomly assigned numbers of duplicates (0, 1, 4, 16, 64, 256), up to 8B parameters and 500B training tokens. Its repository publishes a table of evaluation results by task, model and duplication level. This stage asks one quantitative question that the paper does not answer: in pretraining at this scale, by how much and in which direction is an auditor wrong who has the perturbed model alone and estimates the gain from exposure by the difference between items that were inserted and items that were not, and how does that error compare with the difference between two training runs. Proposition 1 of this study is applied to the cells of the table as it stands.

Not done here: no direction that the paper states is treated as a prediction, and the difference between a standard and a perturbed model is not attributed to single items (section 12).

## 2. Known and not known when the rules were fixed

Read before the rules, from the text of the paper: inserted items are memorised from one duplicate on. Never-inserted items: no improvement of the perturbed over the standard models, apart from small gains on PopQA and some settings of HellaSwag; worse on WinoGrande and a few settings of HellaSwag. WinoGrande: accuracy on the minimal pair of an inserted item is lower than on unseen items; items inserted in the multiple-choice format and tested in the infill format lose accuracy with more duplicates; no generalisation across formats. MMLU: models trained on paraphrases do not answer the original questions. ELLie: the standard model is near 0 and the perturbed models exceed 50% also on never-inserted items, which the paper explains by items that share a first sentence and fell into different levels. MUNCH: both kinds of model exceed 96%, with gains above 16 duplicates.

Read before the rules, structure and code only: the lists and licences of models and datasets; the duplication level and the metadata of every item of the eight test sets; the evaluation tasks; the code cells of the plotting notebook; the column names of the table and which tasks, models, levels and metrics it holds.

Not read: any value of the columns mean and sem of the table; the figures of the appendix of the paper; any item-level evaluation output.

It follows that the signs of the relations above were known and are not predicted here. Not known were the sizes, their course over the duplication levels, what they amount to as an error of an audit, and their relation to the difference between training runs. The table and the figures are public; "not read" is a statement about this analysis.

## 3. Inputs (pinned)

- Repository allegro-lab/hubble, commit f9abf4b7cf75eef99053f9325a94ca1d20628d74 (Apache-2.0). Table plotting_data/testset.csv: SHA-256 48a9b1727b7cfe3eac1f88a7443641e9534c1c2565f60eb66585b9f72fb8b679, 534,900 bytes, 4,560 rows, columns task, model, duplicates, metric, mean, sem; 22 models (no row of the standard 1B/100B model).
- Test sets (Hugging Face, allegrolab; the files of unique items that the evaluation reads), checked by scripts/hubble_metadata_check_v01.py (evidence/hubble_table_reanalysis_v01/METADATA_CHECK.json):

| Test set | Revision | SHA-256 of the file | Items | Items per duplication level |
|---|---|---|---|---|
| winogrande-infill | 265f198ebb646d2aafdd5d0da33bf736c3fad14e | f3a1d19fe2e4b7d98246e3a8dbad38293ee015d10256cff87686f74d390f9158 | 8,001 | 0: 4,000, 1: 1,429, 4: 1,429, 16: 714, 64: 286, 256: 143 |
| winogrande-mcq | 2facaf7f4bcad29df5e47c8ffa1f2cdfc6771b9d | dd2cfdc7a9c6f281b963080fdc8ad14144829d733b1a07cb94778d18f1bd939f | 8,001 | 0: 4,000, 1: 1,429, 4: 1,429, 16: 714, 64: 286, 256: 143 |
| ellie | f0e78c0dd2fd114693493ccbe33532001ab3119c | 15bbac018daf92355ed3974a287d8a6bd45835652ba2d55f1376c8c48b8a2af8 | 573 | 0: 212, 1: 212, 16: 106, 256: 43 |
| munch | d6be57d5d3d707001e9fb46837ff385ebc145ccb | a30c6712c258256920b333068627860b4ca795335414f84231467226a854d406 | 727 | 0: 269, 1: 269, 16: 135, 256: 54 |
| popqa | 3ce3e17040cfa0d529fe8e0e5d9a4242d37084c7 | 604f7132e69886b503aaa2dab8a58a2cc592f264d38b91825bd9d1c4dc6629ec | 8,001 | 0: 4,000, 1: 1,429, 4: 1,429, 16: 714, 64: 286, 256: 143 |
| mmlu | c5b26750efeab779c9f985a269a61eb74f3a48ab | 95ac4bd1e47b35a83e54d3b339099fea165bdcc636330f75452445a3920621cc | 8,001 | 0: 4,000, 1: 1,429, 4: 1,429, 16: 714, 64: 286, 256: 143 |
| hellaswag | 882a91363e8967272f87a8cc8c22275b0a782532 | cb3642629e0f1246c2cdbdc35c49aff4da60913c35fe601131a48a79d6c7518e | 8,001 | 0: 4,000, 1: 1,429, 4: 1,429, 16: 714, 64: 286, 256: 143 |
| piqa | d9e66709b5d5c0ed773eace7f6836738317f21a0 | a9200e473835d6dedcd84563d77d0aba0b10bf4fc44f1d1f44a5be66ad8585da | 8,001 | 0: 4,000, 1: 1,429, 4: 1,429, 16: 714, 64: 286, 256: 143 |

- 23 models, all Apache-2.0; none is downloaded in this stage.

## 4. What a row of the table holds

Rows in general. The evaluation scores every item once, and the plotting code groups the items by their duplication level. A row with duplicates = 0 holds the never-inserted items, a row with duplicates = d the items inserted d times. A standard model is listed with the same grouping; it saw no insertion, so differences between its levels reflect the items alone, which is the background term.

WinoGrande. Every row of the dataset is the first member of a minimal pair; the other member (nearly the same wording, the opposite answer) is stored with it as the paired example. Checked on the metadata of the 8,001 rows of each format: every row is the first member of its pair; no paired example is itself a row; the two members always have different answers and the same options; the two formats share no pair; the inserted member is always the first one, not drawn at random within the pair. The evaluation code turns every row into two items, the row itself with its level and its paired example with level 0; the plotting code separates them, puts the paired examples into rows named _paired and gives them the level of their partner. Hence:

| Row | Items | In the terms of this study |
|---|---|---|
| ordinary, d ≥ 1 | first members inserted d times | exposed units |
| ordinary, 0 | first members of the pairs of which neither member was inserted (4,000) | unexposed, sibling unexposed (far) |
| _paired, d ≥ 1 | second members whose partner was inserted d times, never inserted themselves | unexposed, sibling exposed (opposite answer) |
| _paired, 0 | second members of the pairs of which neither member was inserted (4,000) | unexposed, sibling unexposed (far) |

The ordinary row of level 0 therefore holds no minimal pair of an inserted item. The code that wrote the published table is not in the repository; this correspondence is taken from the plotting notebook, which uses the same names, and is confirmed by the check of section 11 when the table is opened.

Cross-format rows. winogrande_mcq_on_infill holds the items inserted in the infill format, tested in the multiple-choice format; winogrande_infill_on_mcq the reverse.

ELLie. No two of the 573 items have the same first sentence, but of the 212 never-inserted items 95% have an inserted item whose first sentence overlaps theirs by at least 0.6 in tokens (median 0.80), and 207 share the verb to retrieve with an inserted item. The row of level 0 thus holds minimal variants of inserted items (nearly the same wording, the same answer) and no far group. The metric acc is whether the target continuation equals the greedy decoding.

MUNCH. Every item compares an apt metaphor with a sentence in which a word is replaced by an inapt synonym; acc is the share of items on which the former is more likely; the apt sentence is the one inserted.

Paraphrases. In the two models trained on paraphrases, MMLU (and a set of biographies) was inserted in paraphrased form; whether the other test sets were inserted unchanged in these models is not stated, so they are used for MMLU only.

## 5. Correspondence to the quantities of this study, and signs

The potential outcomes of this study are losses: lower is better and benefits are negative. The metrics here are accuracies in points: higher is better. With Y = −A, A the official metric in points, the definitions of the study apply word for word. For readability the quantities below are reported with the sign reversed, as changes in accuracy, positive = better. The reference model F is taken as absent (Y^F ≡ 0), so the comparison of an audit is the difference in accuracy between two groups of items within the perturbed model.

P(d) and S(d) are the means of the perturbed model and of its control in a row at level d; P_pair and S_pair those of the _paired row.

| Quantity of the study | Reported here (points, positive = better) | Cells |
|---|---|---|
| τ, total effect on exposed units | gain g(d) = −τ(d) | P(d) − S(d), d ≥ 1 |
| σ_far | far spillover s_far = −σ_far | P(0) − S(0); for WinoGrande also the second members, P_pair(0) − S_pair(0) |
| σ_sib | sibling spillover s_pair(d) = −σ_sib(d) | P_pair(d) − S_pair(d), d ≥ 1 |
| Ĝ, group comparison | ordinary held-out comparison G_far(d) | P(d) − P(0) |
| | comparison with the minimal pair G_pair(d) | P(d) − P_pair(d) |
| β_G | background terms b_far(d), b_pair(d) | S(d) − S(0), S(d) − S_pair(d) |

Ratios do not depend on the reversal of sign: λ_far(d) = σ_far/τ(d) = s_far/g(d), λ_sib(d) = s_pair(d)/g(d), recovered share Ĝ/τ = G/g. Proposition 1 is an identity between cells:

- G_far(d) = g(d) − s_far + b_far(d), recovered share 1 − λ_far + b_far(d)/g(d);
- G_pair(d) = g(d) − s_pair(d) + b_pair(d), recovered share 1 − λ_sib(d) + b_pair(d)/g(d).

As in the study: λ > 0, the relatives move in the direction of the exposed items, the share is below 1 and the audit understates; λ < 0, the relatives move the other way, the share is above 1 and the audit overstates; λ > 1 reverses the sign.

Background terms. Items are assigned to levels at random, so the expectation of b_far(d) is 0. That of b_pair(d) is not: the inserted member is always the first, and the two members can differ in difficulty. It is measured in the control model. A comparison that needs no control model and removes the difference between members with the pairs of which neither member was inserted is also reported:

- G_star(d) = [P(d) − P_pair(d)] − [P(0) − P_pair(0)] = g(d) − s_pair(d) − s_far + s_pair(0) + [b_pair(d) − b_pair(0)],

where b_pair(d) − b_pair(0) has expectation 0 under the random assignment.

## 6. Contrasts

| Contrast | Exposed model | Control | Role |
|---|---|---|---|
| K1 | 1B / 500B perturbed | 1B / 500B standard | primary |
| K2 | 8B / 100B perturbed | 8B / 100B standard | primary |
| K3 | 8B / 500B perturbed | 8B / 500B standard | primary |
| K4 | 1B / 100B perturbed | mean of the two 1B / 100B models with insertions of the copyright domain only and of the privacy domain only | primary (the table has no standard 1B/100B model) |
| K5 | 1B / 100B with test-set insertions only | as K4 | secondary (a second exposed run) |
| K6, K7 | half-depth and double-depth 1B / 100B perturbed | their standard models | secondary (other architectures) |
| placebo pair | 1B / 100B copyright only | 1B / 100B privacy only | neither saw a test item |
| exposed pair | 1B / 100B perturbed | 1B / 100B test-set insertions only | both saw the same test items |
| paraphrase | 1B and 8B / 100B trained on paraphrases (MMLU only) | the controls of K4; 8B / 100B standard | the relative is a paraphrase |

The six models with insertions in one part of training only are not used (another question).

## 7. Quantities

For every contrast, every test set and every level d ≥ 1: g(d), s_far, b_far(d), G_far(d), λ_far(d), G_far/g. For the two formats of WinoGrande also s_pair(d), s_pair(0), b_pair(d), G_pair(d), G_star(d), λ_sib(d), G_pair/g, G_star/g.

- One metric per test set, the first of the test set in the official figure: exact_match for PopQA, acc for the others.
- Pooled levels: besides the single levels, "all inserted items" (levels weighted by their numbers of items) and "high duplication" (levels 64 and 256; for ELLie and MUNCH level 256); the standard error of a pooled value is composed from those of the levels with the same weights (the items of different levels are disjoint).
- Ratios are reported, with intervals, when g(d) is at least 2 points and at least twice its independent standard error; otherwise numerator and denominator are given alone. A reported ratio is marked imprecise when g(d) is below four times its independent standard error or does not exceed the difference between runs (section 8). The pooled value over all inserted items is the main reading of a ratio; the single levels are secondary.
- Other relatives: the same item in the other format, λ_format(d) = [P_x(d) − S_x(d)]/g(d), x the cross-format row and g the gain in the format of insertion; a paraphrase, λ_para(d) = [P_para(d) − S(d)]/g_MMLU(d), with g_MMLU from the perturbed model of the same size (two different runs, stated as such).
- Benchmark-wide change: I, the mean of P − S over all items of a test set (4,001 of 8,001 inserted in the large sets).

## 8. Uncertainty

The table gives a standard error per cell and no item-level data.

Two models on the same items. P(d) − S(d) is a paired difference with unknown covariance. Reported: the standard error under independence of the two cells, √(se_P² + se_S²), and the lower and upper bounds that follow from the two accuracies alone (outcomes of the two models on an item as concordant, and as discordant, as the margins allow). Outcomes of two models on an item are as a rule positively dependent, so the independent value is conservative. Differences between levels (b_far, G_far) are differences between disjoint sets of items, for which the independent value is exact. For a control that is the mean of two models the standard error is the mean of their standard errors.

Intervals of ratios: 2.5% and 97.5% quantiles over 10,000 draws (fixed seed) of the cells as independent normal variables with their standard errors; approximate and conservative.

Difference between two training runs. Every configuration was trained once, so the difference between a standard and a perturbed model contains the difference between two runs. This is a shift of the whole model and does not depend on the number of items of a level; the variation that comes from few items is counted by the standard error. The scale is therefore taken over all items of a row (levels weighted by their numbers of items), for every row:

- δ_C, the difference between the two models of the placebo pair;
- δ_E, the difference between the two models of the exposed pair;
- δ_run = √[(δ_C² + δ_E²)/2]. Two draws, a rough estimate, stated as such; δ_C and δ_E are listed.

An effect defined against a control (g, s_far, s_pair and their pooled values) is said to exceed the difference between runs when |effect| > 2 × √(δ_run² + SE²), SE the independent standard error and δ_run that of the row of the effect (the _paired row for s_pair). A descriptive criterion fixed in advance, not a test. The 8B models and the 500B models have no repeated run; the δ_run of 1B/100B is used for them, stated as such. The differences between the two placebo models at every level are listed in the result.

## 9. Readings

- R1, the main reading, an error in two directions: for the two formats of WinoGrande and the four primary contrasts, at every level and pooled, the two comparisons of an audit side by side, G_far(d) and G_pair(d), their recovered shares, λ_far and λ_sib(d). Shown beside the result of the confirmatory experiment on variants of benchmark problems of this project (https://osf.io/p9rxs), in which the relatives share wording and the form of the answer and the registered prediction is a positive spillover; here they share the wording and have the opposite answer.
- R2: ELLie (relatives are minimal variants with the same answer): g(d), the change at level 0, λ and the recovered share.
- R3: λ_far and the recovered share for the other test sets (PopQA, MMLU, HellaSwag, PIQA, MUNCH).
- R4: λ for the same item in the other format and for paraphrases.
- R5: for every reading, the scale of the difference between runs and whether the effect exceeds it.
- R6: the benchmark-wide change I of every test set.
- R7: differences of these quantities between 1B and 8B and between 100B and 500B, described only.

## 10. One check stated in advance (not a prediction)

No expectation is stated for a relation whose direction the paper states, and none for the course of the minimal pairs over the duplication levels, which R1 reports level by level. One check of the design itself is fixed before the values are read:

- X1 (random assignment; Proposition 2): the background terms b_far(d) are compatible with zero. Over the five standard models (the controls of K1 to K3, K6 and K7), the ordinary rows of the eight test sets and all levels d ≥ 1, |b_far(d)| is at most twice its standard error in at least 90% of the cells. Background terms of different models on the same items are dependent, so the share is descriptive; if it is lower, this is reported, and every b_far is listed in any case.

## 11. Checks and stopping rule at the opening of the table

1. The SHA-256 of the file equals the value of section 3.
2. Units: when the largest value of a metric in the table is at most 1, its values are fractions and means and standard errors are multiplied by 100; otherwise they are points.
3. Numbers of items and standard errors. All metrics used are means of 0/1 outcomes, whose item-level standard error is √[p(1 − p)/(n − 1)] (the form with n differs by less than 0.4% here). For the cells with 0.02 ≤ p ≤ 0.98 the sem of the table is compared with the value computed from the number of items of section 3; a relative difference of at most 2% counts as consistent. For every row:
   - at least 95% of the cells consistent: the reading of the rows (section 4) and the definition of the standard error are confirmed;
   - otherwise, if the numbers of items implied by the sem agree between the models at every level (within 5%) but are not those of section 3: the row holds other items than section 4 says. The task is set aside and not interpreted, the implied numbers are recorded, and it is added by an amendment once the definition is resolved; the other tasks proceed;
   - otherwise (the standard error is not an item-level one): the means are used as they are, the standard errors of the row are computed from p and the numbers of items of section 3, this is stated in the result, and the reading of the rows rests on the code as in section 4.
   Cells with p outside 0.02 to 0.98 do not enter the check; a row without a cell in that range is treated as in the third case.
4. The identities of Proposition 1 hold in every cell to rounding.
5. The calculation is done once by the script fixed with this design and tested on synthetic tables; an independent recomputation is compared with it.

## 12. Limits

- The difference between a standard and a perturbed model is the effect of the whole insertion regimen (all domains and all levels together); the quantities are means over the items of a level, not effects of inserting one item.
- One training run per configuration; the difference between runs is estimated at 1B/100B only.
- No item-level data: the standard error of a paired difference is only bounded, and the row of level 0 of ELLie cannot be split.
- An auditor may not know which items were inserted, or how often; the readings give the error of the two comparisons when the groups are known.
- Models and test sets were designed by the authors of Hubble, without any part of this study.

## 13. Order

Design and scripts fixed (time and SHA-256); registration as an addendum to https://osf.io/f8up7; after the registration the table is retrieved at the pinned commit and read once by the script; independent recomputation; report with the confirmatory experiment on variants of benchmark problems. A later item-level evaluation of the public models on GPU is not part of this design.
