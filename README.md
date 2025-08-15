# MITSUI-CO.-Commodity-Prediction-Challenge Strategy Overview

## 1  Feature Engineering

Clean and expand the raw training and test sets. Construct a rich time-series feature set, including:

* **Lag features** (`lag_1`, `lag_3`, `lag_7`, …) to capture historical patterns;
* **Rolling-window statistics** (mean, standard deviation, extrema, etc.) to summarise short-term volatility;
* **Difference features** measuring single-day and multi-day changes;
* **Interaction features** (e.g., products and ratios) to model non-linear relationships between variables;
* **Categorical encoding** (Label Encoding) to convert discrete identifiers like `commodity_id` into numeric form.
  Missing values are left intact where possible, leveraging LightGBM’s native handling of NaNs.

## 2  Target-wise Modelling

Because the task involves multiple targets (`target_0`, `target_1`, …), the notebook trains a separate LightGBM regressor for each target. This avoids the performance degradation that can occur with multi-output regression when target distributions differ significantly. All models share the same feature-engineering pipeline but have independent hyper-parameter tuning and feature-importance profiles.

## 3  Cross-Validation & GPU Acceleration

Time-series-aware K-fold cross-validation (using chronological splits) is applied to evaluate generalisation on unseen periods. LightGBM is configured with `device='gpu'` and the `gpu_hist` algorithm, enabling rapid iteration so that multiple targets and folds can be trained in a reasonable time.

## 4  LightGBM Training

Gradient-boosted decision trees are fit on the engineered feature space. Core hyper-parameters (learning rate, tree depth, number of leaves, regularisation terms, etc.) are fine-tuned after initial trials to balance training speed and predictive accuracy. During training, feature importance is recorded to guide iterative refinement.

## 5  Feature Importance Analysis

After training, LightGBM’s `feature_importance` is used to visualise the top-ranking features in horizontal bar charts. These insights inform subsequent iterations — e.g., removing low-value lags or adding new interaction terms.
