# Fraud rules compared with the models

An analyst can check only so many payments a day. So the question is: with the same number
of alerts, who finds more fraud, a few simple rules or a model?

## The rules

| Rule | Conditions (all must be true) |
|---|---|
| Night, abroad, large amount | 23:00-05:59, outside Austria, at least 3 times the usual amount |
| Night, online, large amount | 23:00-05:59, online, at least 3 times the usual amount |
| Many payments, large amount | 6 or more payments in 24 hours, at least 3 times the usual amount |
| Many payments, abroad | 6 or more payments in 24 hours, outside Austria |

A payment is an alert if at least one rule applies. The rules are in
`configs/transactions.yaml` and can be changed there without touching the code.

I chose the limits by common sense before looking at the results and did not adjust them
afterwards. Adjusting them on the same data would make the rules look better than they are.

## The comparison

The rules flag 123 of 6,000 payments. Each other method may then flag its own top 123.

| Method | Fraud cases found (of 90) | Share of alerts that are fraud |
|---|---|---|
| Rules | 44 | 36% |
| Isolation Forest (never sees the labels) | 28 | 23% |
| Logistic regression | 55 | 45% |
| Gradient boosting | 49 | 40% |

The two models are trained in five rounds. Each payment is scored by a model that did not
see it during training.

Logistic regression found 16 cases that the rules missed. The rules found 5 that the model
missed. A McNemar test asks whether such a difference could be chance: p = 0.03, so
probably not. I repeated the comparison on ten new synthetic samples
(`scripts/rules_on_new_samples.py`). Logistic regression was ahead in all ten, with 47 to 59
cases against 29 to 43 for the rules.

## What I take from it

- **Rules** need no labelled fraud cases, work from the first day, and every alert comes with
  its reason. They see only what someone wrote down.
- **The model** finds more, because it weighs all features together, including the type of shop,
  which no rule uses. It needs known fraud cases to learn from.
- They do not find the same cases, so using both can make sense. Checking both lists
  also means more alerts and more work.

## What this does not show

- The payments are synthetic. `scripts/make_transactions.py` gives fraud the same traits
  that the rules look for: night, abroad, large, many payments. Both rules and models profit
  from that. In a bank the numbers would be different, probably lower.
- "Abroad" means outside Austria. With real customers it should depend on where each one lives.
- Fraudsters change their behaviour. Neither the rules nor the model adapt by themselves.
- The comparison counts cases, not the money lost.
