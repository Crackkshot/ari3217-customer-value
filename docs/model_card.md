# Customer value • batch version 1

[Local MLflow version 1](http://127.0.0.1:5051/#/models/ARI3217-CustomerValue/versions/1) · [full-history run](http://127.0.0.1:5051/#/experiments/1/runs/acac6d076b284be7941b1529f022106d) · code d69057f · application 0.2.1

## Account managers

At quarter start, rank active identified accounts for human review before allocating up to 200 calls. Choose a growth or retention objective and reconcile overlaps within that single budget. Growth ranks expected next-quarter revenue. Retention ranks quarterly run-rate times probability of no purchase. Review cancellations, current account context and contact restrictions. These are associations. The model cannot estimate who will respond to a call or guarantee incremental revenue. Exclude credit, pricing, automated exclusion, unidentified shoppers and unrelated retailers. The recommendation API serves a separate model.

On 4,324 accounts for September through November 2011, growth captured 46.10% of realised revenue (95% interval 37.98–53.87%), slightly below the spreadsheet's 46.29%. Retention captured 26.48% of nonbuyer run-rate (17.32–36.96%) versus 25.12%. Do not replace the spreadsheet solely on purchase ranking.

## Data and oversight

[D. Chen, UCI Online Retail II](https://doi.org/10.24432/C5CG6D), [Kaggle CSV](https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci). Of 1,067,371 rows, 22,523 duplicate sheet rows removed. 235,287 missing identifiers limit coverage. Activity requires a purchase within twelve months. Account histories include cancellations, targets use any qualifying purchase and net revenue floored at zero. Inspect country coverage before extending use. No subgroup fairness assurance. Public demonstration key and short pseudonyms permit linkage and possible collisions. Restrict source, logs, registry and predictions to authorised users. No personally targeted deployment from this exercise.

## Engineering and evaluation

18 pre-cutoff features, six mature training quarters (20,500 rows), LightGBM binary and Tweedie models, seed 3217. June validation multiplier 1.371404 applied only to revenue. Frozen temporal regression benchmark previously evaluated in Entry 1. At .5 the confusion matrix by actual negative then positive is [[1921,254],[1077,1072]]. Accuracy .692, precision .808, recall .499, F1 .617. ROC-AUC .77773 (.76503–.79038) clears .760 versus spreadsheet .74566. MAE £423.86 (£377.66–475.80), aggregate ratio .982 (.903–1.062). Raw MAE £411.62, ratio .716. Intervals use 1,000 paired fixed-model customer bootstrap draws and exclude future seasonal uncertainty. Autumn ordering and post-Christmas changes can undermine revenue calibration even with strong ranking.

Follow docs/tracking.md and config/holdout.yaml. Verify fingerprint, registry health, resolved version, finite scores and audit before release. See docs/monitoring.md for quarterly KS ≥.20 review, delayed labels, AUC and revenue triggers. Retrain challengers under review. Release engineer records prior version before approval, moves champion after preflight and restores prior known-good alias and rescores on failure. Demonstration restored version 1 after version 2. Evidence in evidence/entry2/registry.txt and intervals.json.
