# models

Small models written in Crow, on `math` and pie's `nn` and `stats`: least
squares, ridge, the lasso and the elastic net, logistic and softmax
regression, support vector machines (linear and with a radial kernel) and
support vector regression, k nearest neighbours, Gaussian naive Bayes,
k-means, DBSCAN, agglomerative clustering, a Gaussian mixture, principal
components, a decision tree, a random forest, gradient boosting, an
isolation forest and a one-hidden-layer network — four of them trained by
`grad` with no derivative written out — with the metrics that score them,
cross-validation and a parameter search, and the split, scaling,
polynomial features and encodings that prepare their data. Each one fits
the same way every run, and answers the same in `crow run -i` and
`crow run`.

```
deps = map[models = 'github.com/agncrow/pie/packages/models@v0.1.0']
```

`crow install` checks the package out into `crow_modules/models`, and
`crow.lock` pins the commit it took and the hash of the files it
installed. A program imports the models it uses:

```
use models.regression, models.tree
```

## The models

`x` holds a row of features per sample, as a nested array or a matrix; `y`
holds a target (or a class) for each.

| File | Fit | Ask |
|------|-----|-----|
| `regression` | `fit[x, y]` → `Linear[coef, intercept, r2]` | `predict[m, x]` — a number per row |
| `logistic` | `fit[x, y, steps, rate]` → `Logistic[coef, intercept]`, `y` of 0s and 1s | `probability[m, x]`, `classify[m, x]` — a 0 or 1 per row |
| `kmeans` | `fit[x, k, rounds]` → `Clusters[centres, labels]` | `assign[c, r]` — the nearest centre's index |
| `tree` | `fit[x, y, depth]` → the root `Node`, `y` of int classes | `classify[t, r]` — a class for one sample |
| `mlp` | `fit[x, y, hidden, steps, rate, seed_n]` → `Net[w1, b1, w2, b2]`, by `grad` | `probability[net, x]`, `classify[net, x]` |
| `softmax` | `fit[x, y, classes, steps, rate]` → `Softmax[w, b, classes]`, `y` of int classes, by `grad` | `scores[m, x]` — a row of scores per sample; `classify[m, x]` — the greatest's class per row |
| `svm` | `fit[x, y, steps, rate]` → `Svm[w, b]`, `y` of −1s and 1s, by `grad` | `classify[m, x]` — −1 or 1 per row |
| `ridge` | `fit[x, y, penalty]` → `Ridge[coef, intercept]` | `predict[m, x]` — a number per row |
| `knn` | `fit[x, y, k]` → `Knn[x, y, k]` | `classify[m, r]` — the class most of the k nearest have; `predict[m, r]` — their mean target |
| `bayes` | `fit[x, y]` → `Bayes[classes, means, variances, priors]`, `y` of int classes | `classify[m, r]`, `probability[m, r]` — a probability per class, in the order of `m.classes` (sorted) |
| `pca` | `fit[x, k]` → `Pca[means, components, explained]` | `transform[p, x]` — each row's coordinates along the components |
| `forest` | `fit[x, y, trees, depth, seed_n]` → `Forest[trees]`, `y` of int classes | `classify[f, r]` — the class most trees give |
| `metrics` | — | `accuracy`, `precision`, `recall`, `f1` (the class 1 against 0), `rmse`, `mae`, `r2`, each `[truth, guess]` |
| `prepare` | `divide[x, y, share, seed_n]` → `Split[x_train, y_train, x_test, y_test]`; `fit_scale[x]` → `Scale[means, spreads]`; `labels[names]` → `Labels[names]` | `scale[s, x]` — the rows standardised; `polynomial[x, degree]` — the rows with their products of features (classes as columns of ones and zeros are math's `onehot[y, classes]`); `code[l, name]`, `codes[l, names]` — names as ints |
| `boost` | `fit[x, y, trees, depth, rate, min_leaf = 1]` → `Boost[base, rate, trees, losses, importances, ties]`, gradient-boosted regression trees; `fit_classes[x, y, trees, depth, rate, min_leaf = 1]` → `Classes[bases, rate, stages, losses, importances, ties, labels]`, `y` of int classes | `predict[m, x]` — a number per row; `probability[c, x]` — a probability per class per row, in the order of `c.labels`; `classify[c, x]` — the likeliest class per row |
| `lasso` | `fit[x, y, penalty, ratio, steps]` → `Lasso[coef, intercept]`, `ratio` 1 the lasso, 0 ridge, between them the elastic net | `predict[m, x]` — a number per row |
| `kernel_svm` | `fit[x, y, width, c, steps, rate]` → `KernelSvm[x, y, alpha, width]`, a radial kernel, `y` of −1s and 1s | `classify[m, x]` — −1 or 1 per row; `score[m, r]` — a sample's decision value, 0 on the boundary and ±1 at the margin's edges |
| `svr` | `fit[x, y, width, epsilon, penalty, steps, rate]` → `Svr[x, beta, width]`, by `grad` | `predict[m, x]` — a number per row |
| `dbscan` | `fit[x, eps, min_points]` → `Dbscan[labels, clusters]`, −1 for noise | — |
| `agglomerative` | `fit[x, k, linkage]` → `Merged[labels]`, linkage `'single'`, `'complete'` or `'average'` | — |
| `mixture` | `fit[x, k, rounds]` → `Mixture[weights, means, variances]`, by expectation–maximisation | `probability[m, r]` — a probability per curve; `classify[m, r]` — the likeliest curve |
| `isolation` | `fit[x, trees, sample_n, seed_n]` → `Isolation[trees, sample, width]` | `score[f, r]` — an anomaly score, 0 to 1; `anomalies[f, x, threshold]` — the rows scoring at least it |
| `crossval` | `crossval[x, y, folds, seed_n, fitter, scorer]` → `Folds[scores, mean]`; `search[x, y, folds, seed_n, candidates, fitter, scorer]` → `Search[best, score, scores]`, `score` the best candidate's mean score | `fitter` a function of (x, y) — or (x, y, candidate) — answering a model, `scorer` one of (model, x, y) answering a number (`fit_ridge`, `score_ridge` show the shape) |

- `regression` solves the centred inputs by least squares, so the
  intercept is exact and `r2` says how much of `y`'s variance the fit explains
  (1 for a target that does not vary, NaN of one sample). Where the features
  do not settle the coefficients, the smallest that fit are taken. Each
  feature counts at its own scale: a day's return keeps its coefficient
  beside a value in dollars. `linreg` in pie's `stats` is the one-input case.
- `logistic` descends the mean binary cross-entropy, with the weights held
  as a column so that `x * w` is the matrix product.
- `kmeans` takes the first `k` samples as its first centres and stops early
  when no sample changes centre. A centre left without a sample moves to
  the sample farthest from its own, as in scikit-learn.
- `tree` splits on the feature and threshold that leave the least Gini
  impurity, the threshold midway between two samples' values, down to
  `depth` levels or a pure node, as scikit-learn's
  `DecisionTreeClassifier` does. Of splits that tie the first feature's is
  taken (scikit-learn takes one by its own random order), and of classes
  that tie in a leaf the smaller.
- `mlp` has ReLU hidden units and a sigmoid output, and descends the mean
  binary cross-entropy with its gradient by `grad`, nothing written out;
  its weights start from `seed_n`.
- `ridge` solves (XᵀX + penalty·I) coef = Xᵀy on the centred inputs, the
  intercept exact and unpenalised; `penalty = 0` is least squares, the
  smallest coefficients taken where the features do not settle them (one that
  does not vary, or is the sum of others, or more features than rows).
- `lasso` makes least what scikit-learn's `ElasticNet` does, `penalty` its
  `alpha` and `ratio` its `l1_ratio`: the squared error over 2n, plus
  `penalty` times (`ratio` times the coefficients' absolute values and half of
  1 − `ratio` times their squares). `ratio` 0 is `ridge` at n times the
  penalty.
- `knn` keeps the data and does the work when asked: Euclidean distance,
  the smaller class on a tie.
- `svm` adds a hundredth of the weights' squares to the mean hinge loss.
  `kernel_svm` climbs the dual, the bias penalised with the rest: a `rate` of
  1 over the number of rows, or less, climbs at every step, and one much
  larger can swing past the answer and never settle. `svr` has no intercept,
  so its answer falls to 0 far from every training row: take the targets' mean
  away first where it is not about 0.
- `bayes` fits one normal per feature per class, a billionth of the widest
  feature's variance added to each so a constant feature still has a density
  (scikit-learn's `var_smoothing`), and classes by log prior plus log
  densities.
- `pca` takes the first `k` rows of Vᵀ from the SVD of the centred matrix,
  `k` at most the fewer of the samples and the features; `explained` is each
  component's share of the variance. A component's sign is the
  decomposition's, and may be the opposite of scikit-learn's.
- `forest` grows each tree on a bootstrap sample drawn from `seed_n`, each
  split looking at every feature (scikit-learn's `max_features = None`),
  and answers the class most trees give, where scikit-learn averages the
  trees' shares of each class.
- `boost` fits as scikit-learn's `GradientBoostingRegressor` and
  `GradientBoostingClassifier` do: each stage's tree is fitted to the
  negative gradient of the loss at the sum so far — the squared error for
  numbers, the logistic loss for two classes, the multinomial for more,
  with a leaf's value a Newton step for classes — and added at `rate` of
  its say; a tree splits on the feature and the midpoint that reduce the
  squared error most, down to `depth` levels, each side at least
  `min_leaf` samples, as scikit-learn's splitter does. `losses` is the
  training loss after each stage (the mean squared error, or the mean log
  loss), `importances` each feature's share of the gain, and `ties` how
  many nodes another split served just as well, another feature's or
  another threshold of the same. `classify` answers the second of two
  classes that are even, as scikit-learn does. See Against scikit-learn.
- `mixture` gives each curve a mean and a variance per feature, and no
  slant between features (scikit-learn's `covariance_type = 'diag'`, with
  its 1e-6 added to each variance); each begins as one of k-means' groups
  and is refitted for `rounds` rounds.
- `isolation` grows each tree from `sample_n` rows drawn without
  replacement (every row where there are no more), cutting at random a
  feature drawn from those that vary, as Liu, Ting and Zhou's forest does;
  `score` is scikit-learn's `IsolationForest.score_samples` with its sign
  turned.
- `crossval.search` answers the candidate of the greatest score, so an error
  (`rmse`) is handed as its negative; one scored NaN is never the best of
  others that have a score. A program hands `crossval` one kind of model (Crow
  copies no function that takes functions), and not `svm`, `softmax` or
  `mlp`, whose rows crow 0.9.0's type check misreads there. A loop over the
  parts holds any of them, two kinds against each other included:

  ```
  order = prepare.shuffled[len[y]]
  for part in range[5]
      h = crossval.held_out[x, y, order, 5, part]
      m = svm.fit[h.x_train, h.y_train, 300, 0.1]
      log[metrics.accuracy[h.y_test, svm.classify[m, h.x_test]]]
  ```
- `prepare.divide` shuffles the rows from `seed_n` and holds `share` of them
  out, refusing a share that leaves a side with no row; `fit_scale`/`scale`
  standardise by the training rows' means and spreads (a spread of zero read
  as one).

```
use models.regression

m = regression.fit[[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [1.0, 3.0, -2.0, 0.0]]
log[regression.predict[m, [[2.0, 1.0]]]]
```

## What a model refuses

What a model cannot use it answers with an error (`.ok` false, the reason in
`.reason`) that begins with its name:

- Every fit refuses no rows (`dbscan` answers no labels), and a target or a
  class that is not one for each row. `logistic` and `mlp` take the classes 0
  and 1, `svm` and `kernel_svm` −1 and 1, `softmax` whole numbers from 0 to
  `classes` − 1.
- A row asked of a model holds as many features as those it was fitted to.
- A NaN or an infinity among the features is refused, in a fit and in a row
  asked, for it would leave the weights no number and every row the same
  class. `tree`, `forest`, `boost` and `isolation` refuse a NaN and take an
  infinity, which a split tells from any number. `regression`, `ridge`,
  `lasso`, `prepare.scale` and `pca.transform` answer NaN where one is.
- A setting outside its range is refused by name: a penalty, a depth or a
  rate below 0, fewer than one tree, more neighbours, clusters or components
  than the rows allow. A descent whose `rate` carries the weights past any
  number is refused too; one a little smaller may still end far from the
  answer, so look at the fit's own rows first, and scale the features
  (`prepare.fit_scale`).

## Against scikit-learn

`compare.co` takes a folder of data sets scikit-learn fitted — a number
per sample on 150 rows of five features (30 trees of depth 3; 25 of depth
4 with five samples a leaf), two classes on the same (30 of depth 3; 25
of depth 2 with three a leaf), three classes on four features (20 of
depth 3; 15 of depth 2 with four a leaf) — and prints the largest
difference between scikit-learn's answers and this package's, fitted the
same way. Over seven such folders, 42 fits (2026-12-26, scikit-learn
1.9.1):

| Answer | No node split on a tie (15 fits) | One to 52 nodes did (27 fits) |
|---|---|---|
| the predictions, on the training rows | 1e-15 | 1e-15 |
| the probabilities of two and of three classes | 1e-15 | 1e-15 in 14 fits of 19, up to 0.13 in the others |
| the training loss after each stage | 2e-15 | 1e-15 in 22 fits, up to 0.014 in the same five |
| the feature importances | 1e-15 | up to 0.032 |

Two splits can serve a node's samples just as well: two features that
part them the same way, common at the small nodes a deep tree ends in, or
two cuts that part them differently for the same gain, common among
classes, whose gradients take few values. The last digit of the sums then
decides, and in scikit-learn the random order it visits the features in;
this package takes the first of the largest. Where both part the samples
the same way, the trees differ only in the feature the node names: in the
importances, and for a row they were not fitted to. Where they do not,
the answers differ on the training rows too. `ties` counts such nodes: a
fit with none is scikit-learn's, and a larger `min_leaf` leaves fewer.
The package's own tests hold three small fits to scikit-learn's numbers
to 1e-12.

One such folder is kept, and `crow run -i` and `crow run` print the same
lines for it:

```
crow run -i packages/models/compare.co packages/models/reference/expected
```

`reference/reference.py` wrote it (`python packages/models/reference/reference.py`,
with `scikit-learn` in the Python environment), and writes one for another
seed where it is handed a seed and a folder; the other six are its seeds 1
to 6.

## Tests

Each file has its own `test` block, and `example.co` fits every model once
and prints what each answers:

```
crow test packages/models/regression.co
crow run -i packages/models/example.co
crow run packages/models/example.co
```

From pie's root, `crow test --packages models` runs every file's tests
and runs `example.co` in both modes, comparing the output: a test
block runs in the interpreter, so the example is what holds the models to
the compiled program.
