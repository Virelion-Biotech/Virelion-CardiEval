"""Structured trial-development milestones without inventing outcome data."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True, slots=True)
class TrialDevelopmentMilestone:
    product_id: str
    program_id: str
    study_name: str
    study_id: str | None
    milestone_type: Literal["study_enrolment", "site_activation", "patient_randomization", "study_completion", "other"]
    status: Literal["planned", "enrolling", "reported", "completed", "unknown"]
    sites_count_reported: int | None
    patient_randomization_reported: bool | None
    as_of_date: str | None
    outcome_results_status: Literal["not_reported", "reported", "unknown"]
    endpoint_watchlist: tuple[str, ...]
    source_evidence_id: str
    source_status: Literal["company_reported", "registry_reported", "peer_reviewed", "other"]
    interpretation_note: str = ""

    def __post_init__(self) -> None:
        for name in ("product_id", "program_id", "study_name", "source_evidence_id"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} is required")
        if self.milestone_type not in {"study_enrolment", "site_activation", "patient_randomization", "study_completion", "other"}:
            raise ValueError(f"unsupported milestone_type: {self.milestone_type!r}")
        if self.status not in {"planned", "enrolling", "reported", "completed", "unknown"}:
            raise ValueError(f"unsupported milestone status: {self.status!r}")
        if self.outcome_results_status not in {"not_reported", "reported", "unknown"}:
            raise ValueError(f"unsupported outcome_results_status: {self.outcome_results_status!r}")
        if self.source_status not in {"company_reported", "registry_reported", "peer_reviewed", "other"}:
            raise ValueError(f"unsupported source_status: {self.source_status!r}")
        if self.patient_randomization_reported is not None and type(self.patient_randomization_reported) is not bool:
            raise ValueError("patient_randomization_reported must be boolean when supplied")
        if self.sites_count_reported is not None and self.sites_count_reported < 1:
            raise ValueError("sites_count_reported must be positive when reported")
        if any(not item.strip() for item in self.endpoint_watchlist):
            raise ValueError("endpoint_watchlist must not contain blank values")

    def to_dict(self) -> dict:
        row = asdict(self)
        row["endpoint_watchlist"] = list(self.endpoint_watchlist)
        return row


def load_atlas_trial_milestones(path: str | Path) -> list[TrialDevelopmentMilestone]:
    """Import only explicit source-linked clinical_programme_milestone objects."""
    records: dict[str, dict] = {}
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in CardiAtlas bundle at line {line_number}: {exc}") from exc
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError(f"invalid CardiAtlas record at line {line_number}: id is required")
        if row["id"] in records:
            raise ValueError(f"duplicate CardiAtlas record id: {row['id']}")
        records[row["id"]] = row

    product_records = {
        record_id: record for record_id, record in records.items()
        if record.get("record_type") == "therapeutic_product"
    }
    milestones: list[TrialDevelopmentMilestone] = []
    for evidence_id, evidence in records.items():
        if evidence.get("record_type") != "evidence":
            continue
        context = evidence.get("context") or {}
        if not isinstance(context, dict):
            continue
        raw = context.get("clinical_programme_milestone")
        if raw is None:
            continue
        if not isinstance(raw, dict):
            raise ValueError(f"{evidence_id}: clinical_programme_milestone must be an object")
        product_id = raw.get("product_id")
        product = product_records.get(product_id)
        if product is None:
            raise ValueError(f"{evidence_id}: clinical programme references unknown product: {product_id}")
        if evidence_id not in (product.get("evidence_ids") or []):
            raise ValueError(f"{evidence_id}: trial milestone evidence is not linked from product")
        source_status = raw.get("source_status", "company_reported")
        if source_status not in {"company_reported", "registry_reported", "peer_reviewed", "other"}:
            raise ValueError(f"{evidence_id}: unsupported trial milestone source_status")
        sites = raw.get("sites_count_reported")
        if sites is not None and (type(sites) is not int or sites < 1):
            raise ValueError(f"{evidence_id}: sites_count_reported must be a positive integer")
        watchlist = raw.get("endpoint_watchlist") or []
        if not isinstance(watchlist, list) or any(not isinstance(item, str) for item in watchlist):
            raise ValueError(f"{evidence_id}: endpoint_watchlist must be an array of strings")
        milestones.append(TrialDevelopmentMilestone(
            product_id=product_id,
            program_id=str(raw.get("program_id", "")),
            study_name=str(raw.get("study_name", "")),
            study_id=raw.get("study_id"),
            milestone_type=raw.get("milestone_type", "other"),
            status=raw.get("status", "unknown"),
            sites_count_reported=sites,
            patient_randomization_reported=raw.get("patient_randomization_reported"),
            as_of_date=raw.get("as_of_date"),
            outcome_results_status=raw.get("outcome_results", "unknown"),
            endpoint_watchlist=tuple(watchlist),
            source_evidence_id=evidence_id,
            source_status=source_status,
            interpretation_note=str(raw.get("interpretation_note", "")),
        ))
    return milestones


def build_trial_milestone_report(milestones: list[TrialDevelopmentMilestone]) -> dict:
    rows = [item.to_dict() for item in milestones]
    rows.sort(key=lambda row: (row["product_id"], row["program_id"], row["as_of_date"] or ""))
    return {
        "report_version": "1.0",
        "milestone_count": len(rows),
        "milestones": rows,
        "interpretation_policy": {
            "development_milestones_are_not_trial_outcomes": True,
            "company_reported_sites_and_randomization_are_not_independent_verification": True,
            "endpoint_watchlist_is_not_observed_result_data": True,
            "missing_trial_id_is_not_inferred": True,
        },
    }


def write_trial_milestone_report(atlas_bundle: str | Path, output: str | Path) -> dict:
    report = build_trial_milestone_report(load_atlas_trial_milestones(atlas_bundle))
    Path(output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
