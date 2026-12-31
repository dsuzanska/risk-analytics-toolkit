# Assumptions and limits

An assumption is something the toolkit takes for granted. If it is wrong for your data, the
result is wrong too.

## Assumptions

| Assumption | What happens if it is wrong |
|---|---|
| The target column is correct | The model learns the wrong thing, and no check here will notice. |
| All features were known before the loan was granted | The model looks better than it could be in practice. |
| Two identical rows are one loan entered twice | Real loans are deleted. This is a risk mainly for files without an ID column. |
| A value outside the range in the config is an error | A rare but real value is treated as missing. |
| Missing values can be filled with the median or the most common value | If values are missing for a reason, that information is lost. |
| A missed bad loan costs five times a rejected good one | The cut-off of 0.17 changes. The ratio comes from the cost matrix published with the older German Credit data, not from a bank. |
| Every loan costs the same, whatever its size | The cost comparison is only a rough guide. |

## Limits of the data

- German Credit is from 1973-1975, and bad loans were heavily oversampled. The 30% bad rate
  is not a real default rate, so the probabilities cannot be used for real applicants.
- It only contains loans that were granted. Nobody knows how the rejected applicants
  would have done.
- The test set has 300 loans, 90 of them bad. A few points of Gini are noise.
- Some groups look odd: home owners have a 41% bad rate. The labels follow the
  corrected code table of the source, and I left them as they are.
- The other two datasets are synthetic. They show that the checks find errors I put in. They
  do not show how well this would work in a bank. For the fraud rules this matters most, see
  [Fraud rules](fraud_rules.md).

## Limits of the method

- The split is random. A bank would also test on later loans, which German Credit does not
  allow because it has no dates.
- Gradient boosting was not tuned.
- The probabilities are checked but not corrected when they are off.
- Fairness is compared for age only. The group of foreign workers is too small to compare,
  and sex cannot be recovered from this dataset.
- Leaving age out does not remove its influence. Other features can stand in for it, and
  applicants aged 25 or younger are still flagged more often.
- PSI looks at one column at a time and misses changes in how columns relate.

## Limits set by convention

PSI 0.10 and 0.25, p = 0.05, at least 0.03 Gini, at least 30 cases per group and at least 20
cases of each outcome are rules of thumb or my own choices. They are not regulation.

## Not meant for

Real credit decisions. This is a learning project that shows how such a review works.
