# Adaptive label dependencies

Use `dependency='adaptive'` for the default sparse extension. The `classic` option retains the earlier graph and screening policies for paired evaluation. The input is always a feature matrix and a binary target matrix. No dataset name, clean membership, generator seed or reference score enters training.

## Which changes can affect each mode?

| Mode | Input screen | Main prediction |
| --- | --- | --- |
| sparse | Capped per label | Training-only validation chooses the rule, followed by a refit |
| direct | Same capped screen as sparse | Exact unrestricted MAP from the primary logistic polytree |
| reference | Earlier uncapped selection | Unrestricted MAP from the earlier implementation |
| enhanced | Full-input auxiliary predictors | Earlier calibrated ensemble |

The dependency option has no effect in reference or enhanced mode. Direct mode never fits the auxiliary forest or recurring-set decoder. The primary graph estimator uses the same MI strategy in both dependency policies. Its parents and the parents of the optional regional forest are separate. Each is fit on training examples only.

## Numeric features with similar scales

For the regularized screen on suitable continuous data, compare the weighted mean of each label with the overall mean. A training example carrying k positive labels contributes weight 1/k² to each of them. For feature i and label j, let z be the absolute mean difference divided by the feature standard deviation, and let b be the standard deviation of label means divided by the same quantity. Rank by (z + 0.1)b. Only columns with positive marginal information after duplicate suppression are eligible. If separation is unavailable, retain the existing order. This screen and the auxiliary prototype family use the criterion in [selection](selection.md) on their respective fit samples. This is a heuristic for improving localization of regions. It leaves the MLIG count and the direct support cap unchanged.

The prototype for label j uses only that label's screened columns at inference. Its local evidence combines the distance from the estimated center with a penalty for crossing the estimated boundary. Fewer effective points give a softer penalty. Two routes use these local values.

1. Apply a softmax across labels to provide a competitive vote.
2. Transform the unnormalized local values with asinh. Fit one parentless logistic model per label. For each pair, average the squared correlations of each node's residual with the opposite target. Orient a maximum-weight spanning tree under the indegree cap. Remove edges with n times the weight no greater than log(n), where n is the training size. Fit the resulting forest using one local covariate and the selected parents per label.

For exactly one positive label, comparing joint mass to the all-zero state only changes a node and its children. For candidate i the relative log mass equals

```
base_i + sum over children j of
    (softplus(base_j) - softplus(base_j + coefficient_ji))
```

The score is exact for this constrained model. A softmax gives probabilities conditional on one positive. The training holdout considers this candidate only when more than 20% of validation examples have one positive. A tie in the first-stage quality score favors the forest. If selected, `model.calibration.region` is true and the fourth internal channel overrides the three mixture weights. The fourth public output from PACCLDF_predict is a different diagnostic, the best nonempty assignment on the primary tree. Neither constraint applies to the ordinary MAP output.

## Sparse or binary inputs

For recurring sets, compare the log observed frequency with the sum of independent Bernoulli log probabilities under training label frequencies. Clip this log ratio to [−2, 2]. The challenger adds half that value to the log-count bonus and raises the cost of flipping a rare label according to its prevalence. It uses a bonus coefficient of at least 0.06. It retains the unrestricted prediction as a candidate, including sets absent from the training fold.

The standard objective gives one unit each to Exact-Match, example-wise Jaccard, Macro-F1 and Micro-F1. After mixture selection, a second search adds one more unit for Exact-Match. A challenger must improve both Exact-Match and this second objective on the training holdout. If selected, `model.calibration.setLift` is true. Individual F1 scores can decrease. No test prediction is chosen using its target.

## Limits

The per-label cap covers all direct columns used by its local predictors. Joint prediction can propagate information across labels and the union may span every column. The new components are implementation extensions. Results for the calibrated predictor cannot establish attribution to a selector, graph or decoder in isolation.
