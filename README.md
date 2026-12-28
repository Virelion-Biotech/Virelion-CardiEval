# Virelion-CardiEval

CardiEval is an independent evaluation library for cardiac machine-learning models. It evaluates submitted predictions against versioned benchmark packages without requiring access to model internals.


<!-- VALIDATION_PRODUCT_STATUS:BEGIN -->
## Validation and product completion status

**Reviewed 2026-10-14; implementation base `294628f87044`.** **Status: Synthetic/contract/statistical verification; real benchmark adoption incomplete.** This is an evidence-backed scope assessment, not a percentage-complete estimate or a declaration that the product is finished.

| Area | Current evidence / remaining gate |
|---|---|
| Software / operational checks | Automated test sources and CI definitions are present; this documentation audit does not report a new algorithm/data-validation run. |
| Scientific or domain evidence | The strict synthetic kit checks evaluator-controlled labels, metrics, publication and integrity. Binary probability reporting is opt-in; software checks do not establish cardiac model performance or clinical utility. |
| Remaining for the declared product scope | Adopt frozen real benchmark packages and independently produced submissions; enforce appropriate subject/cluster units and subgroup coverage; qualify calibration/clinical-utility reporting and interval behavior for intended tasks; complete deployment signing/key/access-control requirements where needed. |

Evidence and limits: [repository report](validation/README.md). The [organization status index](https://github.com/Virelion-Biotech/Virelion-HeartTwin/blob/main/docs/STACK_VALIDATION_STATUS.md) separates software, numerical, data-readiness and empirical qualification. Code/schema execution or a completed download is not a substitute for endpoint-specific validation.
<!-- VALIDATION_PRODUCT_STATUS:END -->

## What it contains

- Benchmark and task contract validation.
- Exact sample-set validation with optional evaluator-controlled labels/subgroups.
- Classification, diagnostic, calibration, regression, and ranking metrics.
- Bootstrap confidence intervals and paired model comparisons.
- Permutation/Wilcoxon testing and multiple-testing correction.
- Subgroup and robustness analysis.
- Deterministic leaderboard snapshots and historical comparisons.
- Release-artifact verification and SHA-256 integrity records.
- End-to-end evaluation run manifests.
- Versioned machine-readable evaluation contracts.
- A strict synthetic validation kit and CI release checks.

## Installation

```bash
pip install 'cardieval[test]'
pytest
```

For development:

```bash
pip install -e '.[dev]'
ruff check .
pytest
```

## Usage

```bash
cardieval --manifest examples/benchmark_manifest.json \
  --submission examples/submission.jsonl \
  --model-id demo-model \
  --task-file examples/demo_task.json \
  --output cardiEval-report.json
```

For a protected end-to-end run:

```bash
cardieval run --package benchmark-package.json \
  --root ./benchmark-release \
  --submission submission.jsonl \
  --model-id my-model \
  --task-id binary-challenge-detection \
  --report-output outputs/report.json \
  --bundle-output outputs/bundle.json \
  --run-output outputs/run.json
```

## Independent evaluation

The legacy JSONL contract includes y_true for self-contained demonstrations. A protected benchmark should keep reference labels outside the submission and declare them in evaluator-controlled benchmark metadata, then set:

```json
{
  "requires_authoritative_labels": true
}
```

In that mode CardiEval ignores submission-supplied y_true values and uses the benchmark's authoritative labels. Authoritative subgroup assignments can be handled the same way. Keep those benchmark artifacts private until the evaluation window closes.

## Validation

Run the complete local validation kit:

```bash
bash validation/run_all.sh
```

CI additionally runs the full Python 3.10–3.12 / NumPy 1.x–2.x test matrix, linting, dependency checks, package builds, the synthetic end-to-end publication path, and pip-audit.

A successful software test or evaluation run is not evidence of clinical validity, safety, effectiveness, or regulatory acceptance.

## Inputs and outputs

**Inputs:** a versioned benchmark package, task definition, prediction submission, model identifier, and optional evaluation configuration.

**Outputs:** validated evaluation reports, metric/statistical results, confidence intervals, subgroup/robustness summaries, submission bundles, run manifests, leaderboard snapshots, publication comparisons, and integrity records.

## Limitations

Scientific repairs in 1.5.0 add patient/query-aware inference, exact IID accuracy
intervals, reference-bound publication and explicit unavailable-metric reasons.
See [scientific repairs](docs/SCIENTIFIC_REPAIRS.md) and
[statistical methods](docs/STATISTICAL_METHODS.md) for contracts and migration.

CardiEval evaluates serialized model outputs; it is not a raw ECG, imaging, or signal preprocessing pipeline. Real cardiac validation requires a frozen benchmark package with independently controlled labels, explicit split policy, subject-level separation where applicable, and an independently produced model submission. Synthetic validation only establishes software/contract behavior.

Statistical significance does not establish clinical significance or causal validity. Hashes detect accidental substitution or tampering but do not provide authenticity; digital signing, key management, access control, and transport security remain deployment concerns.

## License

GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later). See `LICENSE`.

## Ingest structured clinical evidence from CardiAtlas

CardiEval can load explicitly structured `context.clinical_trial_evidence` objects
from a CardiAtlas JSONL bundle and write a report that retains source type, endpoint
hierarchy, analysis population, prespecification, multiplicity and subgroup caveats.

```bash
cardieval ingest-atlas-clinical-evidence \
  --atlas-bundle ../Virelion-CardiAtlas/data/therapeutic_products/curated_evidence.v1.jsonl \
  --output build/clinical-evidence-report.v1.json
```

Only structured trial objects are ingested; unstructured narrative is never parsed
into numerical endpoint values. The importer verifies that each source evidence
record is linked from the referenced CardiAtlas therapeutic-product record.
Unknown prespecification, multiplicity or interaction-test status remains unknown
and is surfaced as a caveat rather than being coerced to `false` or zero.


## Regeneration versus repair evidence assessment

CardiEval also provides a domain-separated preclinical assessment that keeps cell-cycle entry, mitosis/cytokinesis, cardiomyocyte number/lineage, functional maturation, ventricular function, fibrosis/scar, arrhythmia safety and off-target toxicity independent. It emits a categorical interpretation and caveats, never a composite regeneration score.

```bash
cardieval assess-regeneration \
  --input examples/regeneration/myc_cyclint1_modrna_mi.v1.json \
  --output build/myc-cyclint1-regeneration-report.v1.json
```

The initial source-linked example is Boikova et al. (2026), DOI: 10.1038/s44161-026-00910-7. Its interpretation is intentionally mixed: cell-cycle/division and cardiomyocyte-number findings are separated from ventricular function, while maturation of daughter cardiomyocytes and formal electrophysiological safety remain not assessed. See [the assessment method](docs/REGENERATION_ASSESSMENT.md).


## Commercialization milestone evidence from CardiAtlas

CardiEval can separately ingest jurisdiction-specific product market-access
milestones. It retains regulatory status, reimbursement, commercial availability
and post-market evidence as independent fields and verifies all linked Atlas
evidence and delivery-platform IDs.

```bash
cardieval ingest-atlas-commercialization \
  --atlas-bundle ../Virelion-CardiAtlas/data/therapeutic_products/curated_evidence.v1.jsonl \
  --output build/commercialization-report.v1.json
```

No composite commercialization score is calculated. A sponsor-reported
submission plan is not authorization; a reimbursement benchmark for another
therapy is not the product's reimbursement; trial enrolment is not efficacy.

The companion command `cardieval ingest-atlas-trial-milestones` imports explicit
source-linked study-development milestones (for example, reported enrolment,
site count and randomization) without requiring or inventing clinical outcomes:

```bash
cardieval ingest-atlas-trial-milestones \
  --atlas-bundle ../Virelion-CardiAtlas/data/therapeutic_products/curated_evidence.v1.jsonl \
  --output build/trial-milestones.v1.json
```

An endpoint watchlist is not an endpoint result. Clinical outcomes are only
ingested through the separate structured clinical-trial evidence contract.
