# Archived full-feature benchmark (enhanced mode)

The target is the PACC-LDF row in Table 5 of [Sun and Kudo](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/79009/sun.pdf). Accuracy is example-wise Jaccard. All four measures use one binary prediction matrix per model and fold.

The first run (seed 1, matching the seed in the historical driver) informed development of the joint correction. Two new permutations, seeds 17 and 41, were evaluated after freezing the model. They reuse the same observations. Use the two repeats to assess sensitivity to splits. The original paper's exact folds are unavailable. [Several data statistics differ](datasets.md), particularly for Rcv1s1. These are descriptive comparisons of point estimates. They do not establish statistical superiority.

## Unweighted means across 12 datasets

| Configuration | Exact-Match | Accuracy | Macro-F1 | Micro-F1 | W/T/L |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paper, Table 5 | 0.3269 | 0.4478 | 0.3226 | 0.4812 | — |
| Reference, seeds 17 and 41 | 0.3018 | 0.4152 | 0.2836 | 0.4575 | — |
| Development split, seed 1 | 0.3803 | 0.5366 | 0.3945 | 0.5856 | 48/0/0 |
| Repeat, seed 17 | 0.3725 | 0.5341 | 0.3908 | 0.5847 | 47/0/1 |
| Repeat, seed 41 | 0.3790 | 0.5352 | 0.3921 | 0.5855 | 48/0/0 |
| Both repeats, equal weight | 0.3757 | 0.5346 | 0.3914 | 0.5851 | 47/0/1 |
| All three seeds | 0.3773 | 0.5353 | 0.3924 | 0.5853 | 48/0/0 |
| Grouped features, seed 1 | 0.3755 | 0.5343 | 0.3729 | 0.5826 | 44/2/2 |

W/T/L counts the 48 dataset–metric pairs after rounding each mean to the paper's three decimals. Each dataset's mean averages its own folds, then seeds where relevant. The grouped run places identical feature rows together. Its comparison to the published random-fold results is a sensitivity check only. On matched folds the enhanced model exceeds the MATLAB reference on 48/48 pairs for the two repeats and 48/48 for grouped evaluation.

## Two repeats and differences from the paper

The first value is the mean for seeds 17 and 41. Parentheses contain the signed difference from the published mean.

| Dataset | Exact-Match | Accuracy | Macro-F1 | Micro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Emotions | 0.3381 (+0.0241) | 0.5907 (+0.0447) | 0.6837 (+0.0327) | 0.7022 (+0.0432) |
| Scene | 0.7694 (+0.1744) | 0.8031 (+0.1711) | 0.8177 (+0.1667) | 0.8096 (+0.1656) |
| Yeast | 0.2640 (+0.1390) | 0.5677 (+0.1737) | 0.4563 (+0.1533) | 0.6814 (+0.1754) |
| Birds | 0.5085 (-0.0045) | 0.6267 (+0.0427) | 0.4211 (+0.0631) | 0.5514 (+0.1454) |
| Genbase | 0.9796 (+0.0096) | 0.9905 (+0.0075) | 0.7485 (+0.0085) | 0.9914 (+0.0034) |
| Medical | 0.7101 (+0.0311) | 0.7977 (+0.0397) | 0.3745 (+0.0145) | 0.8204 (+0.0154) |
| Enron | 0.1592 (+0.0102) | 0.4919 (+0.0969) | 0.2250 (+0.0480) | 0.6007 (+0.1087) |
| LanguageLog | 0.2616 (+0.0216) | 0.3397 (+0.0687) | 0.0981 (+0.0301) | 0.3133 (+0.1043) |
| Rcv1s1 | 0.2192 (+0.0742) | 0.4032 (+0.1292) | 0.3303 (+0.1213) | 0.4858 (+0.1358) |
| Corel16k1 | 0.0288 (+0.0108) | 0.1878 (+0.0578) | 0.0942 (+0.0382) | 0.2816 (+0.1346) |
| Bibtex | 0.2391 (+0.0781) | 0.4329 (+0.1369) | 0.3935 (+0.1355) | 0.5123 (+0.1113) |
| Corel5k | 0.0313 (+0.0173) | 0.1839 (+0.0729) | 0.0542 (+0.0142) | 0.2711 (+0.1041) |

## Results that did not exceed the printed means

| Split | Prediction vs paper, including ties |
| --- | --- |
| 1 | — |
| 17 | Birds Exact-Match 0.49612 vs 0.513 |
| 41 | — |
| 17 + 41 | Birds Exact-Match 0.50853 vs 0.513 |
| 1 + 17 + 41 | — |
| Grouped | Birds Exact-Match 0.50233 vs 0.513, Genbase Exact-Match 0.97039 vs 0.970, Genbase Macro-F1 0.55824 vs 0.740, Genbase Micro-F1 0.98818 vs 0.988 |

One group of 149 identical Genbase inputs fills an entire test fold. Only one of 27 labels occurs in that fold. Genbase grouped Macro-F1 is 0.5582 averaged across folds and 0.7746 when computed once on the concatenated out-of-fold predictions. The latter is a separate diagnostic.

## Protocol and scope

- Seeds control a WEKA-compatible Fisher–Yates shuffle. The first eight tasks use five folds and the last four use three. The outer split is never used to fit thresholds, neighbours, weights or graph parameters. The upstream choice of 944 Rcv1s1 columns cannot be verified as label-independent.
- The enhanced mode uses additional prediction channels and calibration. The reference mode shares the same fitted polytree. It approximates the paper's structure search and is independent of the historical Java implementation. Extra work and memory are required for the enhanced path.
- These MATLAB sources were evaluated with GNU Octave 9.4, single-threaded OpenBLAS per process. The included CI workflow also defines a native MATLAB test job. The measurements here are Octave runs.
- [Comparison CSV](comparison.csv) contains the numeric summaries. The benchmark functions save fold assignments, predictions and timings locally. Raw benchmark data are not committed.
