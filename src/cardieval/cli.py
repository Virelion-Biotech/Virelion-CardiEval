"""Command-line entrypoint for CardiEval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .benchmark_package import load_package, verify_package_artifacts
from .atlas_ingest import write_clinical_evidence_report
from .bridge import BridgeEnvelope, validate_envelope
from .bundle import build_bundle, save_bundle
from .evaluator import evaluate_submission, load_submission, save_report, sha256_file
from .integrity import ReleaseManifest, verify_release_manifest
from .models import BenchmarkManifest
from .pipeline import run_evaluation
from .publication import load_bundle, publish_leaderboard, save_snapshot
from .publication_history import compare_snapshots, load_snapshot, save_comparison
from .regeneration_assessment import load_regeneration_assessment, write_regeneration_report
from .registry import BenchmarkTask


def _evaluate(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="cardieval", description="Independently evaluate a model submission")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--task-file")
    parser.add_argument("--task-id")
    parser.add_argument("--output", default="cardieval-report.json")
    parser.add_argument("--bundle-output")
    args = parser.parse_args(argv)
    manifest_path = Path(args.manifest)
    submission_path = Path(args.submission)
    manifest = BenchmarkManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    submission = load_submission(submission_path)
    task = BenchmarkTask.model_validate_json(Path(args.task_file).read_text(encoding="utf-8")) if args.task_file else None
    if task is None and args.bundle_output:
        parser.error("--bundle-output requires --task-file")
    if task is not None and args.task_id and args.task_id != task.task_id:
        parser.error("--task-id does not match --task-file task_id")
    report = evaluate_submission(manifest, submission, model_id=args.model_id, task_contract=task)
    save_report(report, args.output)
    bundle_id = None
    fingerprint = None
    if args.bundle_output:
        bundle = build_bundle(manifest, report, task_id=task.task_id, submission_sha256=sha256_file(submission_path))
        save_bundle(bundle, args.bundle_output)
        bundle_id = bundle.bundle_id
        fingerprint = bundle.evaluation_fingerprint
    print(json.dumps({
        "ok": report.ok,
        "output": args.output,
        "bundle_output": args.bundle_output,
        "bundle_id": bundle_id,
        "evaluation_fingerprint": fingerprint,
        "task_id": report.task_id,
        "primary_metric": report.primary_metric,
        "primary_value": report.primary_value,
        "metrics": {m.name: m.value for m in report.metrics},
    }))
    return 0 if report.ok else 1


def _run(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="cardieval run")
    parser.add_argument("--package", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--report-output", default="cardieval-report.json")
    parser.add_argument("--bundle-output", default="cardieval-bundle.json")
    parser.add_argument("--run-output", default="cardieval-run.json")
    args = parser.parse_args(argv)
    run_manifest = run_evaluation(
        package_path=args.package,
        package_root=args.root,
        submission_path=args.submission,
        model_id=args.model_id,
        task_id=args.task_id,
        report_path=args.report_output,
        bundle_path=args.bundle_output,
        run_manifest_path=args.run_output,
    )
    print(json.dumps({
        "ok": True,
        "run_id": run_manifest.run_id,
        "report": args.report_output,
        "bundle": args.bundle_output,
        "run_manifest": args.run_output,
    }))
    return 0


def _bridge_validate(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="cardieval bridge-validate")
    parser.add_argument("--package", required=True)
    parser.add_argument("--envelope", required=True)
    parser.add_argument("--source-role", choices=["agent", "vex", "eval"])
    args = parser.parse_args(argv)
    package = load_package(args.package)
    envelope = BridgeEnvelope.model_validate_json(Path(args.envelope).read_text(encoding="utf-8"))
    submission = validate_envelope(envelope, package, expected_source_role=args.source_role)
    print(json.dumps({
        "ok": True,
        "message_id": envelope.message_id,
        "source_role": envelope.source_role,
        "task_id": submission.task_id,
        "model_id": submission.model_id,
        "n_predictions": len(submission.predictions),
    }))
    return 0


def _verify_benchmark(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="cardieval verify-benchmark")
    parser.add_argument("--package", required=True)
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)
    package = load_package(args.package)
    errors = verify_package_artifacts(package, args.root)
    print(json.dumps({
        "ok": not errors,
        "benchmark_id": package.benchmark_id,
        "version": package.version,
        "tasks": [task.task_id for task in package.tasks],
        "errors": errors,
    }))
    return 0 if not errors else 1


def _publish(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="cardieval publish")
    parser.add_argument("--task-file", required=True)
    parser.add_argument("--bundles-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    task = BenchmarkTask.model_validate_json(Path(args.task_file).read_text(encoding="utf-8"))
    paths = sorted(Path(args.bundles_dir).glob("*.json"))
    bundles = [load_bundle(path) for path in paths]
    snapshot = publish_leaderboard(bundles, task)
    save_snapshot(snapshot, args.output)
    print(json.dumps({"ok": True, "output": args.output, "n_models": snapshot.n_models, "primary_metric": snapshot.primary_metric}))
    return 0


def _compare(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="cardieval compare")
    parser.add_argument("--previous", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    comparison = compare_snapshots(load_snapshot(args.previous), load_snapshot(args.current))
    save_comparison(comparison, args.output)
    print(json.dumps({"ok": True, "output": args.output, "changed_models": comparison.changed_models}))
    return 0


def _verify(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="cardieval verify")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)
    manifest = ReleaseManifest.model_validate_json(Path(args.manifest).read_text(encoding="utf-8"))
    errors = verify_release_manifest(manifest, args.root)
    print(json.dumps({"ok": not errors, "errors": errors}))
    return 0 if not errors else 1


def _ingest_atlas_clinical_evidence(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="cardieval ingest-atlas-clinical-evidence")
    parser.add_argument("--atlas-bundle", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        report = write_clinical_evidence_report(args.atlas_bundle, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(json.dumps({
        "ok": True,
        "output": args.output,
        "trial_count": report["trial_count"],
        "primary_endpoint_statuses": {
            trial["trial_id"]: trial["primary_endpoint_status"]
            for trial in report["trials"]
        },
    }))
    return 0



def _ingest_atlas_commercialization(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="cardieval ingest-atlas-commercialization")
    parser.add_argument("--atlas-bundle", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        from .commercialization import write_commercialization_report
        report = write_commercialization_report(args.atlas_bundle, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(json.dumps({
        "ok": True,
        "output": args.output,
        "milestone_count": report["milestone_count"],
        "products": sorted({row["product_id"] for row in report["milestones"]}),
    }))
    return 0



def _ingest_atlas_trial_milestones(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="cardieval ingest-atlas-trial-milestones")
    parser.add_argument("--atlas-bundle", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        from .clinical_programmes import write_trial_milestone_report
        report = write_trial_milestone_report(args.atlas_bundle, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(json.dumps({
        "ok": True,
        "output": args.output,
        "milestone_count": report["milestone_count"],
        "programmes": sorted({row["program_id"] for row in report["milestones"]}),
    }))
    return 0


def _assess_regeneration(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="cardieval assess-regeneration")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        assessment = load_regeneration_assessment(args.input)
        report = write_regeneration_report(assessment, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    print(json.dumps({
        "ok": True, "output": args.output,
        "assessment_id": report["assessment_id"],
        "interpretation": report["interpretation"],
        "domain_count": len(report["domains"]),
        "caveat_count": len(report["caveats"]),
    }))
    return 0


def main() -> int:
    argv = sys.argv[1:]
    if argv and argv[0] == "assess-regeneration":
        return _assess_regeneration(argv[1:])
    if argv and argv[0] == "ingest-atlas-clinical-evidence":
        return _ingest_atlas_clinical_evidence(argv[1:])
    if argv and argv[0] == "ingest-atlas-commercialization":
        return _ingest_atlas_commercialization(argv[1:])
    if argv and argv[0] == "ingest-atlas-trial-milestones":
        return _ingest_atlas_trial_milestones(argv[1:])
    if argv and argv[0] == "run":
        return _run(argv[1:])
    if argv and argv[0] == "bridge-validate":
        return _bridge_validate(argv[1:])
    if argv and argv[0] == "publish":
        return _publish(argv[1:])
    if argv and argv[0] == "compare":
        return _compare(argv[1:])
    if argv and argv[0] == "verify":
        return _verify(argv[1:])
    if argv and argv[0] == "verify-benchmark":
        return _verify_benchmark(argv[1:])
    return _evaluate(argv)


if __name__ == "__main__":
    raise SystemExit(main())
