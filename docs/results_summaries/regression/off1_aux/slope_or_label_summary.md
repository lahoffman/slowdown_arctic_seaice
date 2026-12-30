# Slope network scored as a classifier (test AUROC, median)

| tail | model | AUROC | networks or splits |
|---|---|---|---|
| slowdown | CNN, yes or no | 0.619 | 45 |
| slowdown | CNN, slope | 0.621 | 45 |
| slowdown | Logistic on SIE | 0.612 | 9 |
| rapid loss | CNN, slope | 0.666 | 45 |
| rapid loss | Logistic on SIE | 0.653 | 9 |

No network was trained on the rapid loss label, so that row is missing by design.
