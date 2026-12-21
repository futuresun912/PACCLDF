# Sparse prediction and matched controls

All values are descriptive. The [paper](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/79009/sun.pdf) reports Table 5 means to three decimal places. We count a match only when our mean is at least the displayed number before rounding our results. See [all 72 comparisons](sparse_comparison.csv), [grouped splits](grouped_comparison.csv), [ablation means](ablation_means.csv) and [the earlier full-input run](legacy_results.md).

| Protocol | Exact-Match | Accuracy | Macro-F1 | Micro-F1 | At or above target |
| --- | ---: | ---: | ---: | ---: | ---: |
| Table 5, twelve tasks | 0.3269 | 0.4478 | 0.3226 | 0.4812 | — |
| Real 17 | 0.3527 | 0.5140 | 0.3697 | 0.5679 | 45/48 |
| Real 41 | 0.3590 | 0.5139 | 0.3647 | 0.5675 | 46/48 |
| Real 73 | 0.3551 | 0.5147 | 0.3663 | 0.5659 | 41/48 |
| Real mean | 0.3556 | 0.5142 | 0.3669 | 0.5671 | 45/48 |
| Reconstruction 1009 | 0.5624 | 0.7287 | 0.7369 | 0.7522 | 20/24 |
| Reconstruction 2027 | 0.5212 | 0.7061 | 0.7214 | 0.7341 | 18/24 |
| Reconstruction mean | 0.5418 | 0.7174 | 0.7291 | 0.7431 | 20/24 |

One prediction matrix per fold supplies all metrics. We average folds equally, then repetitions equally, then tasks equally. Real seeds 17 and 41 informed development. Seed 73 used the frozen decision rules on the same observations. It is a sensitivity check. Only 40/48 comparisons clear their target on every real split. [Input versions and original splits](datasets.md) limit comparability. Among the nine datasets with exact input duplicates, grouping identical vectors together at seed 73 reduces Genbase Macro-F1 from 0.7326 to 0.5507 and LanguageLog Exact-Match from 0.2329 to 0.1205. These changes also reflect differences in label prevalence between folds.

The six original synthetic matrices are unavailable. Two [reconstructions](synthetic.md) use the same dimensions and independent 2% bit flips with different geometry and noise. The first informed development and the second checks transfer, both with outer seed 17. We took [vector figure estimates](synth_provenance.md) from Fig. 8 and the larger of Figs. 8 and 9 for Accuracy. The expected clean-oracle Exact-Match under this noise model at 60 labels is 0.29755. Finite test samples can exceed this. No improvement on re-generated data can certify performance on the missing draws.

## Comparisons below the reported means

| Dataset | Metric | Measured | Target | Difference |
| --- | --- | ---: | ---: | ---: |
| emotions | Exact-Match | 0.309690 | 0.314000 | -0.004310 |
| genbase | Macro-F1 | 0.739765 | 0.740000 | -0.000235 |
| enron | Exact-Match | 0.146885 | 0.149000 | -0.002115 |
| data40-10 | Micro-F1 | 0.784499 | 0.826430 | -0.041931 |
| data160-20 | Micro-F1 | 0.808304 | 0.823719 | -0.015415 |
| data400-60 | Exact-Match | 0.287004 | 0.316720 | -0.029716 |
| data800-60 | Exact-Match | 0.270742 | 0.293760 | -0.023018 |

## Scope of the evidence

- All 12,078 per-label structural supports in 208 primary folds respect Eq. (19) and the additional caps. Mean local retention across 12 real tasks is 14.78%. Full-model feature unions reach 100% on Corel5k and Corel16k1. Joint inference propagates evidence across labels. Across synthetic masks 2.84% of selected entries are independent nuisance columns. Duplicate source-copy pairs never co-occur in one mask.
- In matched joint MAP fits on each of [reconstruction 1009](ablation_means.csv) and [reconstruction 2027](ablation_2027_means.csv), adding both selectors improves Jaccard by at least 10% relative to full PACC on four of six tasks. Data40-10 and Data800-60 regress on both draws. The two-stage method never achieves the highest Jaccard among all four matched methods in these 12 comparisons. In 12 paired real tasks selection improves Exact-Match on 4 and Jaccard on 3. Fitting was quicker on 12/12 and inference on 11/12 under shared load. Speed rankings are uncontrolled. The full-input control, the within-fit MAP diagnostic and the sparse extension are distinct.
- With datasets as paired units, two-stage MAP minus full PACC means were −0.00604, −0.03199, −0.04551 and −0.04265 in the metric order above. Two-sided exact Wilcoxon signed-rank p-values were 0.5186, 0.0342, 0.0269 and 0.0161 before correction. Holm-adjusted values were 0.5186, 0.0806, 0.0806 and 0.0645. None reached 0.05 after adjustment.
- The learned graph uses approximations. Extra predictors, calibration and the decoder influence the sparse scores. The comparisons do not isolate a universal LDF gain, establish a cross-family 9.4% increase or verify every significance or runtime claim. The historical Java implementation was not used.
- Runs used GNU Octave 9.4 with one OpenBLAS thread per job. Native MATLAB remains untested. The workflow defines a MATLAB smoke test.
