# Adaptive dependencies and sparse prediction

The end-to-end extension met the reference means in **48 of 48 real comparisons** and **23 of 24 reconstructed comparisons**. The only mean below target was Data400-60 Exact-Match (0.303999 vs approximately 0.316720). This is a descriptive benchmark of the extension. It cannot confirm all claims of the original method.

[Task and metric means](v4_comparison.csv) · [Individual runs](v4_by_run.csv) · [Algorithm](dependency.md) · [V3 study](v3_results.md) · [Paper](https://doi.org/10.1007/s10044-018-0711-6)

## Paired comparison

V3 is the classic policy with regularized selection. V4 uses the adaptive policy at the same feature budgets. Each cell uses unrounded scores for comparison with [Table 5](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/79009/sun.pdf) or the [digitized figures](synth_provenance.md). All four metrics use the same decisions within a fold. Average folds within a run, then runs within a task and finally tasks, giving equal weight at each level. In the CSV, draw 0 denotes a real split.

| Protocol | V3 passes | V4 passes | V4 Exact-Match | Accuracy | Macro-F1 | Micro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real 17 | 46/48 | 48/48 | 0.36040 | 0.51877 | 0.37497 | 0.56949 |
| Real 41 | 46/48 | 46/48 | 0.36273 | 0.51778 | 0.37305 | 0.56864 |
| Real 73 | 46/48 | 47/48 | 0.36196 | 0.51914 | 0.36890 | 0.56778 |
| Real 113 | 48/48 | 48/48 | 0.35984 | 0.51591 | 0.37683 | 0.56731 |
| Real 179 | 45/48 | 45/48 | 0.36436 | 0.51769 | 0.36803 | 0.56853 |
| **Real mean** | 47/48 | 48/48 | 0.36186 | 0.51786 | 0.37236 | 0.56835 |
| Draw 1009 | 20/24 | 21/24 | 0.57883 | 0.74763 | 0.75199 | 0.77152 |
| Draw 2027 | 18/24 | 19/24 | 0.53216 | 0.71875 | 0.73042 | 0.74710 |
| Draw 4093 | 22/24 | 23/24 | 0.56941 | 0.74187 | 0.74583 | 0.76567 |
| Draw 8191 | 21/24 | 23/24 | 0.57483 | 0.74264 | 0.75266 | 0.76973 |
| **Synthetic mean** | 19/24 | 23/24 | 0.56381 | 0.73772 | 0.74523 | 0.76350 |

The previous study covered four real splits and three synthetic draws. On that same subset, the real count changed from 47 to 48 and the synthetic count stayed at 20. Adding draw 8191 affects several close comparisons. On the full protocol, 45/48 real and 19/24 reconstructed comparisons passed in every repeat. Real split 179 held out the choice of permutation only. Its misses were Genbase Macro-F1 and Micro-F1, and Enron Exact-Match. Draw 8191 used newly generated observations.

## Gains and costs

- Real Exact-Match changed from 0.35997 to 0.36186, while Micro-F1 changed from 0.56950 to 0.56835. Of 48 means, 10 increased, 24 tied and 14 decreased. Enron Exact-Match rose from 0.147597 to 0.150415. Genbase Macro-F1 at 0.740120 is very close to the 0.740 target.
- All 24 synthetic means increased relative to V3 on the same four draws. Data800-60 Exact-Match at 0.294117 is within 0.0005 of its approximate 0.293760 target. Data400-60 remains below target. The [noise analysis](synthetic.md) explains why sustained exact matches above 0.98^60 are difficult. On Data400-60, 30.61% of reconstructed rows had no flips. As a post-fit diagnostic, the predictions agreed with clean labels on 99.16% of rows on average across folds and draws. Main scores use the observed labels including noise.
- All 20,570 label-fold supports met both limits. Mean per-label retention was 15.33% on real tasks and 16.30% on synthetic tasks, unchanged from V3. On the synthetic tasks the number of selected nuisance columns, counting repeated selections, fell from 2,840 to 0 across 104,261 selections. Feature roles were used only for auditing. The feature union can reach 100%.
- A holdout selected the recurring-set adjustment on 42 of 260 real folds and the singleton forest on 19 of 104 synthetic folds. The underlying primary parent lists stayed fixed. The unaugmented primary MAP reached 21/48 real targets and 11/24 synthetic targets. The end-to-end comparisons combine several interventions and cannot attribute gains to the graph alone.

## Reproduction and limitations

Run `run_dependency_study('data','synthetic','runs/paired')` after [preparing the inputs](datasets.md) and adding `benchmarks` to the MATLAB path. It refits all 364 paired folds. This report uses 286 previous V3 records, 78 fresh V3 folds and 364 fresh V4 folds. The full comparison ran under GNU Octave 9.4. GitHub Actions also exercised native MATLAB and Octave on the regression suite and a small benchmark. Separate checks recomputed scores, split indices, feature budgets and graph structure from the fold records.

Several [real input statistics](datasets.md) differ from the paper. Original synthetic samples and folds are unavailable. Results on these reconstructions do not establish exact replication, general superiority, the improvement over every competing method or a runtime ranking.
