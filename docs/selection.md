# Label-wise screening and subset selection

This page describes the paired V2 and V3 study with `dependency='classic'`. See [the adaptive policy](dependency.md) for changes to the default screen on inputs with comparable scales.

The V3 classic policy changes two steps upstream of fitting the conditional logistic regressions. Both steps use training labels only. The original structure approximation, conditional logistic objective and unrestricted polytree inference are unchanged. The screen that estimates graph edges still uses marginal mutual information. This makes the parents comparable across selectors. The enhanced extension can behave differently because calibration and its local predictors also depend on selected inputs.

## 1. Joint evidence in the MLIG screen

For one training fold let U be the centred feature matrix and T the centred binary label matrix. The default policy computes the multi-response ridge solution B. It solves the smaller of the two systems below.

```
B = (U' U + rho I)^(-1) U' T
B = U' (U U' + rho I)^(-1) T
```

The implementation uses linear solves. Binary attributes retain their units and rho is 0.4 times mean column energy, with a lower bound of 0.5. Otherwise, columns are scaled by their root mean square after centring and rho is one quarter of the training row count. This is a training-time screen. Neither B nor its full input design is required at prediction time.

For column i and label j, setting B(i,j) to zero while keeping other coefficients fixed increases the penalized sum of squares by

```
(||U(:,i)||^2 + rho) * B(i,j)^2.
```

This follows by expanding the quadratic at its minimizer, where the first derivative is zero. It is an upper bound on the loss increase if the remaining coefficients are then reoptimized. It is not a conditional mutual information estimator.

Divide half this increase by the centred response energy and add the result to the empirical marginal mutual information in nats. The factor 0.5 is a heuristic scaling. The joint term only reranks candidates with positive marginal information. Constants, zero-information columns and suppressed exact copies cannot re-enter through that term. Exact-copy suppression is applied to dense matrices with numeric features as in V2. On numeric inputs where positive regions may differ by boundaries more than by linear slopes, the original MI order is retained. The existing prototype criterion detects this case from the training matrix when the standard deviation of the logs of positive column standard deviations is below 0.25 and more than 20% of rows have one label. Sparse nonnegative data and binary inputs use the regularized order. These rules are independent of dataset names and target scores.

The label-specific count is limited both by Eq. (19) and by the explicit per-label cap. In standalone use each numerical budget permits at least one column when one is informative. Zero-information labels may legitimately have empty masks.

## 2. Backward MLCFS with fixed parents

The former forward search could stop at the parent-only model. Instead, begin with the capped MLIG candidates and the fixed parents. Let R be summed target relevance and D the number of variables plus twice their summed pairwise symmetrical uncertainty. The merit is R divided by the square root of D. For the regularized policy, only raw feature to target relevance uses the extra gain, normalized like the mutual information term. Pairwise redundancy and parent relevance keep the original scores. The resulting adjusted relevance is a score and may exceed one.

Removing input i subtracts its relevance from R, and subtracts one plus twice its redundancy with all remaining variables from D. The implementation updates these costs by subtracting one redundancy column after each deletion. Parents cannot be removed. At each step, choose the removal giving the highest merit, and accept it only if its improvement exceeds 1e-12. A set of m candidate columns loses at most floor(m/5). This limit was chosen in development. It is not a requirement of the paper. On small screens fewer than five columns means no backward deletion. The lower bound may increase the number of logistic predictors relative to V2. It does not relax either upper limit on direct inputs.

The policies allow separate checks. Use `forward` and `backward` to hold the MI screen fixed, `screen` to bypass subset elimination, and `regularized` to add joint information to screening and relevance scoring. Reported V2 to V3 effects are combined changes unless a separate ablation is explicitly labeled.

## 3. Unconstrained and nonempty MAP

A sparse node can use a small subset of columns while a joint decision depends on a much larger union. Inspect both fractions. The direct model learns no auxiliary predictor. Its prediction maximizes the fitted joint mass. A task-specific nonempty constraint can be inspected with the fourth prediction output. For an empty optimum, every nonempty competitor first departs from the all-zero traceback either by flipping a component root or by selecting a different local assignment with the destination held at zero. The best change from these alternatives plus optimal descendant tracebacks gives the exact best nonempty assignment. All other components can retain their optima. Tests compare the result with exhaustive enumeration, including ties, disconnected components and extreme logits.

The diagnostic in the benchmarks applies that constraint only when the outer training labels have no empty sets. It is never used to choose the model or counted as the unrestricted MAP score. Observing no empty training labels does not guarantee that all future sets will be nonempty.
