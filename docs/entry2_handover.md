# Diary Entry 2 • reproduction handover

Codex assisted with engineering, history filtering, experiments and this report. Verify the evidence and supply your own reflection, peer exchange and narration.

## Hosted evidence

Publication pending owner approval. Target repository is Crackkshot/ari3217-customer-value. Hosted checks, image digest and branch protection remain unverified.

## Public source and privacy

Source master a3d4157 maps to public implementation d69057f94d5645230758fc8cc9a42db7a5bb2400. [Full map](commit-map.csv) and [filtering decisions](provenance.md) cover 34 private commits, 24 retained and 10 empty after filtering. Revision 0df8000 added the missing read-only batch input mount for API recency lookup and aligned API version metadata. No changes to the task, gate, hyperparameters or expected hashes.

Only synthetic test examples, aggregate results and the public demonstration key are intended for publication. Gitleaks and manual review cover history, tracked paths, Compose substitutions, source overlap, evidence and image inputs. The build context allows application Python, configuration and packaging. Code-only image smoke checked API import and absence of private data files. See [local image](../evidence/entry2/image.txt). Pattern checks cannot certify absence of every sensitive value. Credentials and private models never belong in the repository.

## Verification

Fresh dependencies and original Kaggle CSV verified. The initial public implementation incorrectly split a two-word nonproduct code. Integrity rejected 4,325 rows. Correcting the parser restored the original 4,324 and SHA-256 2dc34804a071ba916e7fdea7897da05b296a2f4f3f445d8afad00174fcb03244. Customer-sorted serialization is sensitive to column order, pandas, floating-point formatting and line endings.

[Parallel Make CI](../evidence/entry2/final-ci.txt) passed lint, 48 tests, temporal validation, AUC ≥ .760 and Docker checks. [Negative control](../evidence/entry2/red.txt) at 5b1859d uses an incorrect demonstration key and stops at validation. Leave demo/reject-invalid-key unmerged.

## Results and run IDs

[MLflow experiment 1](http://127.0.0.1:5051/#/experiments/1) is local and isolated from the original services. All recorded comparison fits use clean d69057f. [Parameter and score records](../evidence/entry2/runs.json) and [comparison with original](../evidence/entry2/reproduction.txt) show zero maximum differences across six non-runtime metric sets, 1,000-draw intervals and quarterly measurements. The [standalone run](../evidence/entry2/standalone.json) also matched including item-kNN hit@10 .411052 versus popularity .302472.

| Protocol | Training rows | AUC | MAE £ | MLflow run |
|---|---:|---:|---:|---|
| forward | 20500 | 0.777734 | 411.62 | f06dfd5995c34f34ba437a81bef46171 |
| random | 20500 | 0.792636 | 352.27 | 5043320013154b0bb70e2d2cbdd2b0cc |
| full | 20500 | 0.777734 | 423.86 | acac6d076b284be7941b1529f022106d |
| year | 16122 | 0.777036 | 416.56 | 62446f7a48864cd28315fd51b819d31d |
| half | 8584 | 0.767502 | 419.88 | 45e7e101d09a4469ae3c2c6b60c5aef0 |
| quarter | 4324 | 0.764041 | 424.07 | 748378980b994b5485905a81e286ff56 |

Raw revenue in first two rows, fixed June multiplier 1.371404 in remaining rows. Each test has 4,324 disjoint rows. Random AUC rose .014902 with later training observations, seven shared target quarters and 2,914 shared customers. Forward shares 4,008 customers but no target periods. Seasonal mix also differs. The September 2011 benchmark was used in Entry 1. [Intervals](../evidence/entry2/intervals.json) use paired customer draws with replacement, seed 3217, 1,000 valid attempts. AUC .77773 [.76503,.79038] versus spreadsheet .74566 [.73119,.75985]. Calibrated ratio .982 vs raw .716. Growth share 46.10% vs spreadsheet 46.29%, retention share 26.48% vs 25.12%. No evidence of causal call lift.

The predeclared six-quarter champion and four-quarter challenger cleared the unchanged gate. [Registry evidence](../evidence/entry2/registry.txt) shows 1 → 2 → 1 and identical restored predictions. Separate local SQLite metadata and artifact storage preserve the existing registry. Local model links require this server. [Drift results](../evidence/entry2/drift.csv) include all six expanding-window IDs. Summary run 497786137113440c99543a9d1fd4ea83 in experiment 2. December 2010 AUC .780 coexisted with 2.614 forecast ratio. March 2011 recency KS .333 did not coincide with a comparable AUC drop. See [monitoring policy](monitoring.md).

## Screenshot sequence

1. Show this split table and the [bootstrap plot](../evidence/entry2/intervals.png) alongside the .760 ADR.
2. In GitHub Actions open Customer value, filter master and expand checks → make ci to show validated hash, AUC and image test. Open demo/reject-invalid-key separately, expand the red step and include the skipped publish job and URL.
3. Show the version and sha tags, package digest and source revision in GitHub Packages. Keep credentials and personal information outside the frame.
4. In local MLflow select Entry2 → full and year. Show commit, seed, metrics and gate. Open Models → ARI3217-CustomerValue → version 1 for the description, then show registry.txt with matching first and last champion digests.
5. Present [quarterly KS and AUC](../evidence/entry2/drift.png) with December ratio, delayed labels, review owner and retraining criteria. Do not infer concept drift from KS alone.
6. Complete [peer exchange](peer_review.md) and document one genuine resulting card change before presenting. No peer feedback has been supplied.
