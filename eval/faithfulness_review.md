# Faithfulness review

Tick each claim: does the cited code actually support it?
Flags are tripwires, not verdicts — read flagged claims first.

## q002 — How does LogisticRegression choose/handle its solver?

- [ ] supported  `LogisticRegression` provides an `'auto'` option for the `solver` parameter, which selects a good default solver based on the values of `l1_ratio`, `n_samples`, and `n_features`:  ⚠ uncited
- [ ] supported  For `l1_ratio == 0`: `'lbfgs'` [sklearn/linear_model/_logistic.py:1110-1830]
- [ ] supported  For `l1_ratio > 0` and `n_samples >= n_features`: `'newton-cd-gram'` [sklearn/linear_model/_logistic.py:1110-1830]
- [ ] supported  For `l1_ratio > 0` and `n_features > n_samples`: `'newton-cd'` [sklearn/linear_model/_logistic.py:1110-1830]
- [ ] supported  The specific solver to use is checked and resolved during the call to `fit` via the `_check_solver` function [sklearn/linear_model/_logistic.py:1110-1830].
- [ ] supported  Additionally, different solvers impose constraints regarding supported penalties and multiclass handling (for instance, `'saga'` supports elastic-net/L1/L2 with multinomial support, while `'liblinear'` is restricted to binary classification and L1/L2 without elastic-net) [sklearn/linear_model/_logistic.py:1110-1830].

## q003 — How does StandardScaler compute and store mean_ / scale_?

- [ ] supported  `StandardScaler` computes the mean and variance statistics during `fit` or `partial_fit` (via `_partial_fit`) [sklearn/preprocessing/_data.py:886-914, sklearn/preprocessing/_data.py:916-950, sklearn/preprocessing/_data.py:952-1096].
- [ ] supported  Depending on whether the input is a sparse matrix or dense array, it uses functions like `mean_variance_axis`, `incr_mean_variance_axis`, or `_incremental_mean_and_var` to calculate the mean and variance per feature, storing them in `mean_` and `var_` [sklearn/preprocessing/_data.py:996-1057].
- [ ] supported  Then, if `with_std=True`, it computes `scale_` by taking the square root of `var_` (after handling potential zero variances using `_is_constant_feature` and `_handle_zeros_in_scale`), or sets `scale_ = None` if `with_std=False` [sklearn/preprocessing/_data.py:730-1193, sklearn/preprocessing/_data.py:1063-1077].

## q004 — How does cross_val_score split data and score each fold?

- [ ] supported  `cross_val_score` evaluates a score by calling `cross_validate` with a single metric scorer (created via `check_scoring(estimator, scoring=scoring)`) [sklearn/model_selection/_validation.py:485-651].
- [ ] supported  Specifically, it performs the following steps:  ⚠ uncited
- [ ] supported  It determines the cross-validation splitting strategy using `check_cv(cv, y, classifier=is_classifier(estimator))` [sklearn/model_selection/_validation.py:76-416].
- [ ] supported  It obtains the train/test splits by calling `cv.split(X, y, ...)` [sklearn/model_selection/_validation.py:76-416].
- [ ] supported  It uses `Parallel` and `delayed(_fit_and_score)` to parallelize training the estimator and computing the score across the cross-validation splits [sklearn/model_selection/_validation.py:76-416, sklearn/model_selection/_validation.py:485-651].
- [ ] supported  It returns only the test scores array (`cv_results["test_score"]`) from the aggregated dictionary returned by `cross_validate` [sklearn/model_selection/_validation.py:485-651].

## q005 — How does HistGradientBoostingClassifier handle missing values?

- [ ] supported  `HistGradientBoostingClassifier` has native support for missing values (`NaN`s) [sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py:1878-1889].
- [ ] supported  During training, the tree grower learns at each split point whether samples with missing values should go to the left or right child based on potential gain [sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py:1879-1885].
- [ ] supported  When predicting, samples with missing values are assigned to the corresponding left or right child [sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py:1885-1887].
- [ ] supported  If a given feature encounters no missing values during training, samples with missing values are mapped to the child that has the most samples [sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py:1887-1889].

## q006 — Where is GradientBoostingClassifier's fit logic implemented?

- [ ] supported  The fit logic for `GradientBoostingClassifier` is inherited from `BaseGradientBoosting` and `BaseHistGradientBoosting`.  ⚠ uncited
- [ ] supported  It is implemented in `BaseGradientBoosting.fit` in `sklearn/ensemble/_gb.py` [sklearn/ensemble/_gb.py:596-805] and `BaseHistGradientBoosting.fit` in `sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py` [sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py:415-1001].

## q007 — How does VotingClassifier fit its estimators and handle voting weights?

- [ ] supported  `VotingClassifier` fits its estimators by first checking the target type (`y`) to ensure it is binary or multiclass [sklearn/ensemble/_voting.py:340-388].
- [ ] supported  It then encodes the target labels using a `LabelEncoder` stored in `self.le_`, determines the classes `self.classes_`, transforms `y` into integer-encoded labels, and delegates the fitting process to `super().fit` [sklearn/ensemble/_voting.py:388-394].
- [ ] supported  Voting weights are handled through the `weights` parameter [sklearn/ensemble/_voting.py:209-214].
- [ ] supported  During prediction, if `voting='hard'`, the weights (`self._weights_not_none`) are passed to `np.bincount` to weight the occurrences of predicted class labels [sklearn/ensemble/_voting.py:417-424].
- [ ] supported  If `voting='soft'`, the weights are passed to `np.average` when computing the weighted average probability across the predicted probabilities of the sub-estimators [sklearn/ensemble/_voting.py:448-460].

## q008 — How does IsolationForest fit and compute anomaly scores?

- [ ] supported  `IsolationForest.fit` validates the input data `X`, handles sample weights, sets up random states, determines the actual `max_samples_` based on the configuration (such as `"auto"`, integer, or float), and calculates `max_depth` [sklearn/ensemble/_iforest.py:285-345].
- [ ] supported  It then calls `super()._fit` to fit the ensemble of trees and computes the average path lengths and decision path lengths for each tree [sklearn/ensemble/_iforest.py:346-359].  ⚠ no-identifier-in-cited-lines
- [ ] supported  If `contamination` is set to `"auto"`, `offset_` is set to `-0.5`; otherwise, `offset_` is computed using the percentiles of the training scores via `_score_samples` [sklearn/ensemble/_iforest.py:360-376].
- [ ] supported  Anomaly scores are computed through `score_samples` (and its private helper `_score_samples`), which validates the input and calls `_compute_chunked_score_samples` [sklearn/ensemble/_iforest.py:471-523, sklearn/ensemble/_iforest.py:532-567].
- [ ] supported  This chunks the input data and computes chunk-wise scores using `_compute_score_samples` [sklearn/ensemble/_iforest.py:532-567].
- [ ] supported  `_compute_score_samples` utilizes joblib `Parallel` to execute `_parallel_compute_tree_depths` across the trees in parallel (using a thread-based backend), aggregates the resulting path depths, and calculates the final anomaly scores based on the average path lengths [sklearn/ensemble/_iforest.py:569-627].

## q010 — How does Ridge solve its regression problem and handle the alpha parameter?

- [ ] supported  `Ridge` minimizes the objective function:  ⚠ uncited
- [ ] supported  $$\|y - Xw\|^2_2 + alpha * \|w\|^2_2$$  ⚠ uncited
- [ ] supported  The `alpha` parameter is a float or array-like constant (default=1.0) that multiplies the L2 regularization term, controlling the regularization strength; it must be a non-negative float in `[0, inf)` [sklearn/linear_model/_ridge.py:1043-1051].
- [ ] supported  When an array is passed, penalties are assumed to be specific to the targets and must correspond in number [sklearn/linear_model/_ridge.py:1051-1055].
- [ ] supported  Depending on the chosen `solver` ('auto', 'svd', 'cholesky', 'lsqr', 'sparse_cg', 'sag', 'saga', or 'lbfgs'), `Ridge` and its backend routines solve the primal or dual problem using different methods (such as SVD, Cholesky decomposition, conjugate gradient, LSQR, SAG/SAGA, or L-BFGS-B when `positive=True`) [sklearn/linear_model/_ridge.py:1085-1159].

## q012 — How does LinearRegression fit using least squares?

- [ ] supported  When fitting dense training data, `LinearRegression` uses Ordinary Least Squares via `scipy.linalg.lstsq`, with `cond=self.tol`, and transposes the resulting coefficients [sklearn/linear_model/_base.py:734-738].
- [ ] supported  When fitting sparse training data without positive constraints, it centers the sparse matrix using a `LinearOperator` and solves the least squares problem using `scipy.sparse.linalg.lsqr` (with `atol=self.tol` and `btol=self.tol`) for either a 1D target vector or in parallel across multiple targets if `y` is 2D [sklearn/linear_model/_base.py:698-733].

## q013 — How does ElasticNet fit with L1 and L2 penalties?

- [ ] supported  `ElasticNet` minimizes an objective function that combines L1 and L2 penalties along with a mean squared error term, defined as:  ⚠ uncited
- [ ] supported  $$\frac{1}{2 n_{\rm samples}} \cdot \|y - X w\|_2^2 + \alpha \cdot {\rm l1\_ratio} \cdot \|w\|_1 + 0.5 \cdot \alpha \cdot (1 - {\rm l1\_ratio}) \cdot \|w\|_2^2$$ [sklearn/linear_model/_coordinate_descent.py:918-927]
- [ ] supported  Alternatively, if controlling the L1 and L2 penalties $a$ and $b$ separately such that $\alpha = a + b$ and ${\rm l1\_ratio} = \frac{a}{a + b}$, the penalty terms are equivalent to $a \cdot \|w\|_1 + 0.5 \cdot b \cdot \|w\|_2^2$ [sklearn/linear_model/_coordinate_descent.py:918-941].
- [ ] supported  The model is fit using coordinate descent in the `fit` method of the `ElasticNet` class in `sklearn/linear_model/_coordinate_descent.py` [sklearn/linear_model/_coordinate_descent.py:1022-1249].

## q014 — How does MinMaxScaler compute data_min_ and data_max_ in partial_fit?

- [ ] supported  `MinMaxScaler.partial_fit` computes `data_min_` and `data_max_` by taking the minimum and maximum values along each feature axis (`axis=0`) using `xpx.nanmin` and `xpx.nanmax` [sklearn/preprocessing/_data.py:467-537].
- [ ] supported  On subsequent passes after the first pass, it updates them by taking the element-wise minimum with the previous `self.data_min_` and maximum with the previous `self.data_max_` [sklearn/preprocessing/_data.py:467-537].

## q015 — How does OneHotEncoder determine categories during fitting?

- [ ] supported  The `OneHotEncoder` determines categories during fitting by calling its internal `_fit` method within the `fit` method located in `sklearn/preprocessing/_encoders.py` [sklearn/preprocessing/_encoders.py:972-998].
- [ ] supported  By default (`categories='auto'`), the encoder derives the categories based on the unique values in each feature, or they can be specified manually using the `categories` parameter [sklearn/preprocessing/_encoders.py:476-1251].

## q016 — How does PolynomialFeatures generate interaction features in transform?

- [ ] supported  In `PolynomialFeatures.transform`, interaction features are generated depending on whether the input `X` is sparse or dense [sklearn/preprocessing/_polynomial.py:391-573]:
- [ ] supported  For CSR sparse matrices with a maximum degree of 3 or less, `_create_expansion` is called with `interaction_only=self.interaction_only` to generate the expansion [sklearn/preprocessing/_polynomial.py:421-447].
- [ ] supported  For other sparse matrices (such as CSC or higher degrees), combinations of input features are iterated over using `self._combinations(...)`, and column features are multiplied together using `X[:, [col_idx]].multiply(out_col)` when `interaction_only=True` restricts the terms to distinct input features [sklearn/preprocessing/_polynomial.py:448-472, sklearn/preprocessing/_polynomial.py:195-209].
- [ ] supported  For dense arrays, the loop over degrees $\ge 2$ checks `if self.interaction_only:` and adjusts the starting index (`start += index[feature_idx + 1] - index[feature_idx]`) to skip non-interaction (power $\ge 2$ of the same feature) terms before performing the vectorized multiplication [sklearn/preprocessing/_polynomial.py:534-560].

## q017 — How does LabelEncoder encode class labels during fitting?

- [ ] supported  During fitting, `LabelEncoder` ensures the input target `y` is a 1D column/array, and then computes unique labels using `_unique(y)`, storing them in the `classes_` attribute [sklearn/preprocessing/_label.py:87-102].
- [ ] supported  When using `fit_transform`, it also returns the encoded integer labels obtained from `_unique(y, return_inverse=True)` [sklearn/preprocessing/_label.py:104-119].

## q018 — Where is GridSearchCV's search and refit logic implemented?

- [ ] supported  `GridSearchCV` inherits its search scheduling infrastructure and refit logic from `BaseSearchCV` (whose `_run_search` method is defined in `sklearn/model_selection/_search.py`) [sklearn/model_selection/_search.py:777-838].
- [ ] supported  The specific `_run_search` implementation for `GridSearchCV` is located in `sklearn/model_selection/_search.py` within the `GridSearchCV` class [sklearn/model_selection/_search.py:1709-1721].

## q019 — How does train_test_split shuffle and split arrays?

- [ ] supported  The `train_test_split` function wraps input validation, uses `next(ShuffleSplit().split(X, y))` (or `StratifiedShuffleSplit` if `stratify` is not None), and applies it to the input data to split arrays into random train and test subsets [sklearn/model_selection/_split.py:2753-2946].
- [ ] supported  Specifically, the splitting logic is as follows:  ⚠ uncited
- [ ] supported  If `shuffle` is `False`, it checks that `stratify` is `None` (otherwise raising a `ValueError`), and generates sequential train and test index arrays [sklearn/model_selection/_split.py:2753-2946].
- [ ] supported  If `shuffle` is `True`, it selects either `StratifiedShuffleSplit` (if `stratify` is provided) or `ShuffleSplit` (if `stratify` is `None`), creates an instance with the calculated train and test sizes and `random_state`, and takes `next(cv.split(X=arrays[0], y=stratify))` to obtain the train and test indices [sklearn/model_selection/_split.py:2753-2946].
- [ ] supported  Finally, it indexes and returns the arrays using `safe_indexing` [sklearn/model_selection/_split.py:2753-2946].

## q020 — How does StratifiedKFold generate stratified folds?

- [ ] supported  To generate stratified folds, `StratifiedKFold._make_test_folds` performs the following steps:  ⚠ uncited
- [ ] supported  It checks that the target type of `y` is supported ("binary" or "multiclass") [sklearn/model_selection/_split.py:681-711].
- [ ] supported  It encodes `y` by order of appearance using `np.unique` [sklearn/model_selection/_split.py:713-718].  ⚠ no-identifier-in-cited-lines
- [ ] supported  It validates that `n_splits` is not greater than the number of members in each class and issues a warning if `n_splits` exceeds the number of members in the least populated class [sklearn/model_selection/_split.py:720-736].
- [ ] supported  It determines the optimal number of samples from each class in each fold via round-robin allocation over the sorted encoded `y` (`y_order[i :: self.n_splits]`) [sklearn/model_selection/_split.py:738-746].  ⚠ no-identifier-in-cited-lines
- [ ] supported  It creates blocks of fold indices for each class corresponding to the calculated allocation, optionally shuffles them if `shuffle=True`, and assigns them to the test folds for each class [sklearn/model_selection/_split.py:748-759].
