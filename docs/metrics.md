# The metrics: AUC, Gini, calibration and PSI

Three different questions:

| Question | Metric |
|---|---|
| Does the model rank risky loans above safe ones? | AUC, Gini |
| Are the predicted probabilities true? | Calibration |
| Do today's applicants still look like the ones the model learned from? | PSI |

A model can pass one and fail another. If you halve all its probabilities, the Gini stays
the same, but the calibration is wrong.

## AUC

Take one bad loan and one good loan at random. AUC is the chance that the bad one has the
higher risk score. 0.5 is guessing, 1.0 is perfect.

**Example.** Two bad loans score 0.9 and 0.4. Two good loans score 0.5 and 0.1. That
makes four pairs. The bad loan is higher in three of them, so AUC = 3/4 = 0.75.

## Gini

`Gini = 2 x AUC - 1`

The same information on a scale where guessing is 0 and perfect is 1. In the example:
2 x 0.75 - 1 = 0.5. Banks usually quote Gini, so the reports do too.

**German Credit:** AUC 0.776, Gini 0.551 on the test set.

Gini says nothing about whether a predicted 20% really means 20%.

## Calibration

If the model gives 100 loans a risk of 20%, about 20 of them should turn out bad. This
matters as soon as the number itself is used, for example in the cost-based cut-off.

The toolkit checks it in three ways, all on the test set:

1. **Rating grades.** Loans are sorted by score and cut into equal groups, A to E. The
   bad rate should rise from grade to grade.
2. **Average gap.** Loans are cut into ten groups. For each group the predicted rate is
   compared with the observed one.
3. **Hosmer-Lemeshow test.** It asks whether the gaps are larger than chance would explain.
   A p-value below 0.05 means yes.

**German Credit:**

| Grade | Loans | Predicted | Observed |
|---|---|---|---|
| A | 60 | 7% | 5% |
| B | 60 | 17% | 15% |
| C | 60 | 27% | 37% |
| D | 60 | 40% | 25% |
| E | 60 | 63% | 68% |

Grade D did better than grade C, so the order is broken there. The average gap is 7.7
percentage points and p = 0.09. The test finds no clear proof of bad calibration. That is
not the same as proof of good calibration, because 300 loans are few.

## PSI (Population Stability Index)

PSI compares the distribution of one feature, or of the score, in two samples.

1. Cut the old sample into ten groups of equal size. A column with ten or fewer different
   values gets one group per value.
2. Work out the share of each group in the old and in the new sample.
3. For each group: `(new - old) x ln(new / old)`. Add them up.

**Example.** Two groups, 50% and 50% before, 60% and 40% now:

`(0.6 - 0.5) x ln(0.6 / 0.5) + (0.4 - 0.5) x ln(0.4 / 0.5) = 0.018 + 0.022 = 0.04`

| PSI | Meaning in the reports |
|---|---|
| below 0.10 | stable |
| 0.10 to below 0.25 | monitor |
| 0.25 and above | significant shift |

These limits are a rule of thumb. PSI shows that something moved. It does not show why, or
whether the model got worse. For that you need the outcomes of the new loans.

German Credit has no later sample, so PSI is shown on the synthetic loans. There the loan
amounts moved (0.149, monitor) and the score stayed stable (0.090).

An empty group would make the logarithm impossible, so its share is set to 0.01%. Missing
values are left out for numbers and count as their own group for text columns.

## Also in the reports

- **KS:** the largest distance between the score curves of good and bad loans.
- **Brier score:** the average squared error of the probabilities. Lower is better.
