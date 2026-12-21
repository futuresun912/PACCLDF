# V3 results and scope

We compared versions on the same training and test rows. For each sparse model, the raw-feature screen and subset search are the intended intervention. Parent lists were identical in all 286 paired records. The two sparse policies share the logistic fitting code and exact unconstrained MAP decoder. The separate full-input PACC baseline learns its own graph. All four scores in each row come from one set of predictions per fold.

## End-to-end sparse extension

| Protocol | V2 passes | V3 passes | Exact-Match | Accuracy | Macro-F1 | Micro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real 17 | 45/48 | 46/48 | 0.35782 | 0.51881 | 0.37510 | 0.57098 |
| Real 41 | 46/48 | 46/48 | 0.36059 | 0.51757 | 0.37299 | 0.57024 |
| Real 73 | 41/48 | 46/48 | 0.36044 | 0.51882 | 0.36843 | 0.56852 |
| Real 113 | 43/48 | 48/48 | 0.35819 | 0.51593 | 0.37614 | 0.56839 |
| Real mean | 45/48 | 47/48 | 0.35926 | 0.51778 | 0.37317 | 0.56953 |
| Draw 1009 | 20/24 | 20/24 | 0.56308 | 0.72954 | 0.73741 | 0.75295 |
| Draw 2027 | 18/24 | 18/24 | 0.52133 | 0.70644 | 0.72177 | 0.73442 |
| Draw 4093 | 22/24 | 22/24 | 0.55350 | 0.72370 | 0.73167 | 0.74713 |
| Synthetic mean | 20/24 | 20/24 | 0.54597 | 0.71989 | 0.73028 | 0.74483 |

A pass means that the unrounded mean reaches the value in Table 5 or the [digitized synthetic reference](synth_provenance.md). The primary counts are per task and metric. Folds, repetitions and then tasks are averaged with equal weights at each level. All four targets were reached on 11/12 real tasks and 2/6 reconstructed tasks on average. Passing a single split does not establish uniform performance. Read the [dataset limitations](datasets.md) and [reconstruction assumptions](synthetic.md).

## What changed under strict MAP

On the new real split, V3 minus V2 joint MAP was 0.01191 / 0.02471 / 0.04056 / 0.03242 in the order shown above. The exact two-sided signed-rank comparisons use the 12 tasks as paired units and adjust the four outcomes within each comparison using Holm. 3 of the four V3 to V2 gains reached the adjusted 0.05 level. Relative to full-input PACC, V3 MAP changed by 0.00647 / -0.00780 / -0.00894 / -0.01012, with 0 significant gains. These are comparisons between implementations on the same split. They do not test differences against published point estimates or prove equivalence.

Among 16,080 label and fold pairs with both classes, the number of logistic nodes using no raw columns changed from 2,837 to 0. Averaged across real tasks, logistic input retention changed from 3.26% to 12.58%. Including all local predictors, retention was 14.79% and 15.34%. All masks pass the additional caps and the imbalance budgets. The union can still span the full feature set.

On matched nonconstant logistic masks, the mean real-data between-fold Jaccard increased from 0.5236 to 0.5288 while the mean binary-mask correlation decreased from 0.6416 to 0.6255. These descriptive diagnostics do not establish a consistent stability improvement.

The nonempty MAP diagnostic never substitutes for ordinary MAP in the main comparisons. The full extension includes other scoring channels, calibration and set decoding. Its results do not establish the benefit of feature selection alone.

## Protocol

Real seeds 17, 41 and 73 reuse development data. Real seed 113 used fixed rules on a new split of those observations. Reconstructed draws 1009 and 2027 use split 17. Draw 4093 uses split 113 and was held back during model design. The original synthetic files and the publication's exact folds are unavailable. The three paired full-input controls show a relative Accuracy gain of at least 10% on 4/6, 4/6 and 4/6 reconstructed tasks. We cannot confirm this gain uniformly, the full family-wide claim or the published runtime ranking.

The MATLAB sources ran in GNU Octave 9.4 with single-threaded OpenBLAS per process. Native MATLAB has not been run here. No Java code is used in training, prediction or evaluation.

[Per-task results](v3_comparison.csv) · [Paired tests](v3_paired_tests.csv) · [Implementation](selection.md) · [V2 study](v2_results.md) · [Paper](https://doi.org/10.1007/s10044-018-0711-6)
