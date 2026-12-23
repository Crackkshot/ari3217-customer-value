# Diary Entry 2 • reproduction handover

Codex assisted with engineering, history filtering, experiments and this report. Verify the evidence and supply your own reflection, peer exchange and narration.

## Hosted evidence

[Public GitHub repository](https://github.com/Crackkshot/ari3217-customer-value) · [Hosted log excerpts](../evidence/entry2/hosted.txt)

| GitHub Actions run | Branch and revision | Observed result |
|---|---|---|
| [Passing checks and publication](https://github.com/Crackkshot/ari3217-customer-value/actions/runs/51391151490) | master · 493172017b2f8e6b5ac96e6e75d1eef5a1643a7a | Verified original CSV, 48 tests, frozen hash, AUC .777734, build, image smoke and GHCR push |
| [Deliberate validation failure](https://github.com/Crackkshot/ari3217-customer-value/actions/runs/51391151467) | demo/reject-invalid-key · dba3814a80f4e854a53ec8cf5fc1f2b0fc128bfa | 48 tests passed. Real benchmark regeneration with the wrong key failed validation with exit 2. Publication skipped. Branch unmerged. |

The initial [master](https://github.com/Crackkshot/ari3217-customer-value/actions/runs/51390975208) and [demo](https://github.com/Crackkshot/ari3217-customer-value/actions/runs/51390972254) attempts failed before validation because the Ubuntu 26.04 runner could not install Python 3.14.4. Pinning Ubuntu 24.04 on both branches kept the interpreter unchanged. Synthetic test fixtures never enter the performance gate.

### Container release

[GHCR package](https://github.com/users/Crackkshot/packages/container/package/ari3217-customer-value) · `ghcr.io/crackkshot/ari3217-customer-value:0.2.1`

Commit tag `sha-493172017b2f8e6b5ac96e6e75d1eef5a1643a7a` and version tag resolved to the same digest in the passing run. Reproduce the exact release with

```bash
docker pull ghcr.io/crackkshot/ari3217-customer-value@sha256:c9dda300e4a43f55fac37578f83983c46dc893f26838ffd075f4bce7f7b3c6cb
```

An independent pull with empty Docker configuration succeeded. OCI source and revision matched the repository and passing commit. A network-disabled inspection imported API 0.2.1, checked 54 application files and found no artifacts directory or private file extension matches. Model inputs are mounted separately at runtime. The documentation-only evidence update runs checks with publication disabled to preserve the release tag.

### Branch policy and evidence

The required job on master is `checks` from GitHub Actions, with up-to-date branches required. The policy covers administrators and disallows force pushes and branch deletion. No additional reviewer requirement for this individual project. Keep the red demonstration branch separate. Use a new branch and pull request for subsequent work.

The original repository remains local at a3d4157. All reachable historical blobs on the approved branches were checked against the 4,324 benchmark pseudonyms without a match. Both plot files show aggregate data only. The demo key is public, so treat all locally generated rows as potentially reidentifiable.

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
2. Open run 51391151490 and expand checks → Run make ci to show validated hash, AUC and image test. Open run 51391151467 separately, expand the red step and include the skipped publish job and URL.
3. Open the green run’s publish job → Build from checked commit and publish. Capture both matching digest lines and the final Clean application tree output. Show the version and sha tags in GitHub Packages. Keep credentials and personal information outside the frame.
4. In local MLflow select Entry2 → full and year. Show commit, seed, metrics and gate. Open Models → ARI3217-CustomerValue → version 1 for the description, then show registry.txt with matching first and last champion digests.
5. Present [quarterly KS and AUC](../evidence/entry2/drift.png) with December ratio, delayed labels, review owner and retraining criteria. Do not infer concept drift from KS alone.
6. Complete [peer exchange](peer_review.md) and document one genuine resulting card change before presenting. No peer feedback has been supplied.
