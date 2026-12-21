# Synthetic benchmark reconstruction

The six task dimensions and 2% independent label-flip probability follow [Sun and Kudo, Table 3 and Section 7.3](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/79009/sun.pdf). We use the HyperCubes strategy and default half-edge range of [Tomás et al., Sections 3.2–3.3](https://doi.org/10.1016/j.entcs.2014.01.025). The original seeds, realized cube parameters and folds are unknown. The generated tasks test the stated mechanism. Differences from the figure values can reflect differences in synthetic samples and geometry.

| Task | Rows | Relevant | Irrelevant | Copied | Labels | Folds | MLIG r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Data40-10 | 500 | 20 | 10 | 10 | 10 | 5 | 0.15 |
| Data80-10 | 500 | 40 | 20 | 20 | 10 | 5 | 0.15 |
| Data120-20 | 1000 | 60 | 30 | 30 | 20 | 5 | 0.15 |
| Data160-20 | 1000 | 80 | 40 | 40 | 20 | 5 | 0.15 |
| Data400-60 | 2000 | 200 | 100 | 100 | 60 | 3 | 0.05 |
| Data800-60 | 2000 | 400 | 200 | 200 | 60 | 3 | 0.05 |

From the repository root in MATLAB or GNU Octave, prepare all four realizations using the following commands.

```matlab
addpath('benchmarks')
prepare_synthetic('synthetic',[1009 2027 4093 8191])
```

Each generation seed gets a separate directory. Choose separate output directories for different generated datasets, even when using the same cross-validation seed. The two 60-label tasks are large-scale by the paper's designation. Set `largeScale=true` for these when training manually.

## Sampling decisions

For each of q labels, draw a half-edge e uniformly in [(q/10+1)/q, 0.8] and each center coordinate uniformly in [−(1−e), 1−e]. Allocate observations in proportion to e using largest remainders so the sample size is exact. Draw relevant coordinates uniformly in each assigned cube. Give a row every label whose cube contains it. Flip each label independently with probability 0.02 and keep empty sets resulting from flips. Add independent uniform noise features on [−1,1] and exact copies of a random subset of distinct relevant columns. Shuffle rows and columns. Every realization uses a local Park–Miller stream, with a dataset-specific starting state and no changes to the global RNG.

`meta` records original feature roles, the copy-to-source mapping, cube parameters, initial cube assignments and noise masks. They support post-fit audits only. The model receives the observed feature and label matrices. Hidden geometry, clean labels and feature roles must never enter fitting or calibration. Because a copied relevant feature can be equally predictive, count exact duplicates separately from wholly irrelevant columns. Matching these dimensions and the sampling rules does not recreate the paper's exact label frequencies or cardinalities.

## Interpreting exact match under noise

Suppose a predictor knows the exact clean label vector for an observation and cannot observe the random flips. Matching every clean bit is optimal for exact match against the noisy vector. The expected exact match at q labels is then 0.98^q. This equals 0.8171, 0.6676 and 0.2976 at 10, 20 and 60 labels, respectively. A prediction differing on k bits has conditional success probability 0.02^k × 0.98^(q−k). This argument bounds the expectation for fresh independent noise. A finite test sample may exceed that bound. In particular, synthetic figure targets near or above 0.2976 for 60 labels cannot be guaranteed across new random draws.
