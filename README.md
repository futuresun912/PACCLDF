# PACC-LDF in MATLAB

Multi-label classification with polytree-augmented classifier chains and label-dependent features. Training, prediction, synthetic generation and evaluation run in MATLAB without Java or external MATLAB toolboxes.

[Paper](https://doi.org/10.1007/s10044-018-0711-6) · [Manuscript](https://eprints.lib.hokudai.ac.jp/repo/huscap/all/79009/sun.pdf) · [Results and limitations](docs/results.md) · [Real data](docs/datasets.md) · [Synthetic data](docs/synthetic.md)

## Quick start

Run from the repository root.

```matlab
test_paccldf
demo_paccldf
```

Use one row per example. Features must be finite and labels binary, with one column per label.

```matlab
opts = struct('maxFeatureFraction',0.20);
model = PACCLDF_train(Xtrain,Ytrain,opts);
[pred,scores,map] = PACCLDF_predict(model,Xtest);
metrics = PACCLDF_metrics(Ytest,pred);
disp(model.sparsity)
```

The metrics are Exact-Match, example-wise Jaccard (Accuracy), Macro-F1 and Micro-F1. Two empty sets have Jaccard 1. A label with no true or predicted positives contributes zero to Macro-F1.

## Prediction on large inputs

Request only the outputs you need. With a calibrated mixture or region model, one or two outputs skip joint MAP traceback. Direct and reference models skip marginal probabilities when only decisions are requested. The optional third input limits the number of rows processed at once. Input and returned matrices still occupy memory for all examples.

```matlab
pred = PACCLDF_predict(model,Xtest,512);
[pred,scores] = PACCLDF_predict(model,Xtest,512);
```

For linear sparse models, sparse test matrices can stay sparse. Training can still use dense working matrices. The [regression tests](test_paccldf.m) check the individual output paths and batched predictions.

## Choosing a predictor

The default sparse extension uses a capped local feature set for each label. It fits conditional logistic nodes and obtains exact joint MAP by message passing on the fitted polytree. It also evaluates auxiliary predictors and decision rules on an inner holdout before refitting. The [adaptive policy](docs/dependency.md) adds region-based label dependencies for suitable numeric inputs and tests a frequency correction for recurring label sets on sparse or binary inputs. These extensions go beyond the published algorithm.

- `pred` contains the final decisions. `scores` are pre-correction scores, so a cutoff at 0.5 can produce different decisions.
- `map` is the unrestricted MAP of the primary logistic polytree. To skip all auxiliaries, set `mode='direct'`. In this mode the first output equals MAP and the second contains fitted marginals.
- A fourth optional output is the most probable nonempty assignment on that tree. It leaves the other outputs unchanged.

```matlab
opts = struct('mode','direct','selector','regularized','maxFeatureFraction',0.20);
m = PACCLDF_train(Xtrain,Ytrain,opts);
[map,marginals,~,nonempty] = PACCLDF_predict(m,Xtest);
```

## Feature cost and options

Inspect `model.features` for direct support, `model.logitFeatures` for the primary logistic subsets, `model.parents` for the primary graph and `model.budget` for the imbalance-based counts. If present, `model.region.parents` describes the auxiliary forest. The direct limit is the smaller of the MLIG count and `max(1,floor(D*maxFeatureFraction))` in sparse and direct modes. `model.sparsity` reports the mean, maximum and union fractions. The union may include every column. Training uses dense working matrices, and saved auxiliary models may contain transformed examples or labels.

| Option | Default | Purpose |
| --- | --- | --- |
| mode | sparse | Also direct, reference (earlier uncapped MAP) and enhanced (earlier full-input ensemble) |
| dependency | adaptive | Use classic for the earlier sparse policies |
| selector | regularized | See [screen and subset policies](docs/selection.md) for backward, screen and forward |
| lambda | 0.1 | Squared slope penalty on summed logistic loss |
| maxParents | 3 | Maximum indegree, 1 through 6 |
| largeScale | automatic | True for 100 or more labels. Explicitly true for both 60-label synthetic tasks in the benchmarks |
| featureFraction | automatic | Base MLIG fraction of 0.15, or 0.05 at large scale |
| maxFeatureFraction | 0.20 | Additional per-label cap in sparse and direct modes |
| seed | 17 | Inner shuffle seed independent of the outer fold seed |
| kernelLimit | 5200 | Kernel size control. The sparse fit uses at most 384 Nyström centers |

## Reproduce the comparisons

Follow [data preparation](docs/datasets.md) to prepare the 12 real datasets. Python is optional for data preparation. Use a separate output directory for each run and keep fold records private. They contain test labels and sample indices.

```matlab
addpath('benchmarks')
benchmark_sparse('data','runs/one','emotions',179);
s = summarize_sparse('runs/one',179);
% Or run the complete paired study, including four synthetic draws
run_dependency_study('data','synthetic','runs/paired')
```

The complete study fits 364 folds per policy. Real split seeds are 17, 41, 73, 113 and 179. Independently reconstructed synthetic draws 1009, 2027, 4093 and 8191 use splits 17, 17, 113 and 179 respectively. The benchmark caps are 0.273 for Emotions, 0.40 for Scene, 0.104 for Medical and 0.20 elsewhere. Standalone training uses the supplied options throughout.

To reproduce the [earlier selector comparison](docs/v3_results.md), call `run_selection_study('data','synthetic','runs/selection')`. It pins the classic dependency policy. The [full-input comparison](docs/legacy_results.md) uses `benchmark_paccldf`. In `enhanced` mode, neighbour selection now breaks ties at 12 decimal places by training order. Archived scores can differ at this cutoff. The default sparse mode does not use this rule.

Original synthetic samples and exact paper folds are unavailable. Each comparison uses one prediction matrix per fold across all metrics. Read the [per-task evidence](docs/results.md) before drawing conclusions about the paper.

## Citation

If you use PACC-LDF in your research, please cite the following paper.

```bibtex
@article{sun2019paccldf,
  author  = {Sun, Lu and Kudo, Mineichi},
  title   = {Multi-label classification by polytree-augmented classifier chains with label-dependent features},
  journal = {Pattern Analysis and Applications},
  year    = {2019},
  volume  = {22},
  number  = {3},
  pages   = {1029--1049},
  doi     = {10.1007/s10044-018-0711-6},
  url     = {https://doi.org/10.1007/s10044-018-0711-6}
}
```
