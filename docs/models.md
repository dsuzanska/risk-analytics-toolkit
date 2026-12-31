# Why these two models

The question is not "which model is the most accurate?" but "is a complex model worth
it here?". That needs one simple model and one complex one.

## Logistic regression: the baseline

- Each feature adds to the score or takes away from it. You can show how a single
  applicant got their score.
- It gives a probability, which the cost calculation needs.
- It works with little data. The training set has 700 loans, 210 of them bad.
- Weakness: it assumes that effects add up. It does not notice that two features
  might be harmless alone and risky together, unless someone adds that by hand.

Text columns become 0/1 columns, which gives 64 inputs for 700 loans. That is a lot, so the
model is regularised: large weights are penalised. The strength of the penalty is
picked by cross-validation on the training data, using log loss, because log loss
punishes probabilities that are too extreme.

## Gradient boosting: the challenger

- It builds many small decision trees, each one correcting the errors of the ones before.
- It finds curves and combinations of features without being told to look for them.
  That is exactly what logistic regression misses.
- Weakness: 200 trees cannot be read like a formula. SHAP shows which features
  mattered, but it explains the model after the fact.

The settings are fixed: 200 trees, depth 3, learning rate 0.05, 80% of the rows per tree.
I did not tune them. A tuned version might do a little better.

## Why not something else

- **A single decision tree** is easy to read, but it changes a lot when the data changes a little.
- **Random forest** would also work as a challenger. One complex model is enough to
  answer the question.
- **XGBoost or LightGBM** use the same idea. The scikit-learn version needs no extra
  library, and speed does not matter with 1,000 rows.
- **A neural network** has far more parameters than this dataset can support.

## How the choice is made

Both models get the same training data and are compared by Gini in 5-fold
cross-validation. Gradient boosting wins only if it is at least 0.03 better. I set this
limit myself: a smaller gain would not justify losing a model that can be read directly.

| German Credit | Gini in cross-validation | Spread between folds | Gini on the test set |
|---|---|---|---|
| Logistic regression | 0.581 | 0.054 | 0.551 |
| Gradient boosting | 0.580 | 0.077 | 0.566 |

Gradient boosting is slightly ahead on the test set, but that does not change the choice.
The gap is 0.015 on 300 loans, and picking the winner on the test set would make the
test result look better than it is.

This does not mean that logistic regression is always as good. With more data or
stronger interactions between features, gradient boosting could win.
