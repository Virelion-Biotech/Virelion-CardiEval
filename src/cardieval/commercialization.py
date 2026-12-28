"""Import jurisdiction-specific commercialization milestones from CardiAtlas.

Market access is intentionally kept separate from clinical efficacy. This module
never infers approval, reimbursement, launch, or post-market evidence from trial
enrolment or company commentary.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

RegulatoryStatus = Literal[
    "not_started", "regulatory_consultation", "submission_preparation",
    "application_submitted", "under_review", "authorized", "rejected",
    "withdrawn", "unknown",
]
ReimbursementStatus = Literal[
    "not_assessed", "evidence_preparation", "application_submitted",
    "under_review", "reimbursed", "not_reimbursed", "unknown",
]
CommercialStatus = Literal[
    "not_available", "planned", "launched", "suspended", "discontinued", "unknown",
]
PostMarketEvidenceStatus = Literal[
    "not_planned", "planned", "study_in_preparation", "enrolling", "ongoing",
    "completed", "not_reported", "unknown",
]

_ALLOWED = {
    "regulatory_status": set(RegulatoryStatus.__args__),
    "reimbursement_status": set(ReimbursementStatus.__args__),
    "commercial_status": set(CommercialStatus.__args__),
    "post_market_evidence_status": set(PostMarketEvidenceStatus.__args__),
}


@dataclass(frozen=True, slots=True)
class CommercializationMilestone:
    product_id: str
    product_name: str
    jurisdiction: str
    regulatory_status: RegulatoryStatus
    reimbursement_status: ReimbursementStatus
    commercial_status: CommercialStatus
    post_market_evidence_status: PostMarketEvidenceStatus
    authority: str | None
    as_of_date: str | None
    evidence_ids: tuple[str, ...]
    source_status: Literal["company_reported", "regulatory_document", "registry_reported", "peer_reviewed", "mixed", "unclassified"] = "unclassified"
    scope_note: str = ""

    def __post_init__(self) -> None:
        for name in ("product_id", "product_name", "jurisdiction"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} is required")
        for field_name, allowed in _ALLOWED.items():
            if getattr(self, field_name) not in allowed:
                raise ValueError(f"unsupported {field_name}: {getattr(self, field_name)!r}")
        if len(set(self.evidence_ids)) != len(self.evidence_ids):
            raise ValueError("commercialization evidence_ids must be unique")
        if self.source_status not in {"company_reported", "regulatory_document", "registry_reported", "peer_reviewed", "mixed", "unclassified"}:
            raise ValueError(f"unsupported source_status: {self.source_status!r}")

    def to_dict(self) -> dict:
        result = asdict(self)
        result["evidence_ids"] = list(self.evidence_ids)
        return result


def load_atlas_commercialization(path: str | Path) -> list[CommercializationMilestone]:
    """Load only explicit market_access_records with exact product/evidence linkage."""
    records: dict[str, dict] = {}
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in CardiAtlas bundle at line {line_number}: {exc}") from exc
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            raise ValueError(f"invalid CardiAtlas record at line {line_number}: id is required")
        if record["id"] in records:
            raise ValueError(f"duplicate CardiAtlas record id: {record['id']}")
        records[record["id"]] = record

    milestones: list[CommercializationMilestone] = []
    for product_id, product in records.items():
        if product.get("record_type") != "therapeutic_product":
            continue
        evidence_ids = product.get("evidence_ids") or []
        if not isinstance(evidence_ids, list):
            raise ValueError(f"{product_id}: evidence_ids must be an array")
        platform_ids = product.get("delivery_platform_ids") or []
        if not isinstance(platform_ids, list):
            raise ValueError(f"{product_id}: delivery_platform_ids must be an array")
        for platform_id in platform_ids:
            platform = records.get(platform_id)
            if platform is None or platform.get("record_type") != "delivery_platform":
                raise ValueError(f"{product_id}: linked delivery platform not found: {platform_id}")
        entries = product.get("market_access_records") or []
        if not isinstance(entries, list):
            raise ValueError(f"{product_id}: market_access_records must be an array")
        for index, item in enumerate(entries):
            if not isinstance(item, dict):
                raise ValueError(f"{product_id}: market_access_records[{index}] must be an object")
            linked = item.get("evidence_ids") or []
            if not isinstance(linked, list):
                raise ValueError(f"{product_id}: market_access_records[{index}].evidence_ids must be an array")
            if not set(linked) <= set(evidence_ids):
                raise ValueError(f"{product_id}: market access evidence is not linked from product")
            missing = [
                evidence_id for evidence_id in linked
                if evidence_id not in records or records[evidence_id].get("record_type") != "evidence"
            ]
            if missing:
                raise ValueError(f"{product_id}: market access evidence records missing or invalid: {missing}")
            tier_values = {
                (records[evidence_id].get("metadata") or {}).get("reporting_status", "unclassified")
                for evidence_id in linked
            }
            recognized = {"company_reported", "regulatory_document", "registry_reported", "peer_reviewed"}
            tier_values = {value if value in recognized else "unclassified" for value in tier_values}
            source_status = (
                next(iter(tier_values)) if len(tier_values) == 1
                else ("mixed" if tier_values else "unclassified")
            )
            milestones.append(CommercializationMilestone(
                product_id=product_id,
                product_name=str(product.get("name", "")),
                jurisdiction=str(item.get("jurisdiction", "")),
                regulatory_status=item.get("regulatory_status", "unknown"),
                reimbursement_status=item.get("reimbursement_status", "unknown"),
                commercial_status=item.get("commercial_status", "unknown"),
                post_market_evidence_status=item.get("post_market_evidence_status", "unknown"),
                authority=item.get("authority"),
                as_of_date=item.get("as_of_date"),
                evidence_ids=tuple(linked),
                source_status=source_status,
                scope_note=str(item.get("scope_note", "")),
            ))
    return milestones


def build_commercialization_report(
    milestones: list[CommercializationMilestone],
) -> dict:
    """Report four independent axes; deliberately no composite commercial score."""
    rows = [item.to_dict() for item in milestones]
    rows.sort(key=lambda row: (row["product_id"], row["jurisdiction"], row["as_of_date"] or ""))
    return {
        "report_version": "1.0",
        "milestone_count": len(rows),
        "milestones": rows,
        "interpretation_policy": {
            "regulatory_reimbursement_commercial_and_post_market_states_are_independent": True,
            "company_reported_status_is_not_regulatory_authorization": True,
            "trial_enrolment_is_not_efficacy": True,
            "no_composite_market_access_score": True,
            "missing_status_is_not_inferred": True,
        },
    }


def write_commercialization_report(
    atlas_bundle: str | Path, output: str | Path,
) -> dict:
    report = build_commercialization_report(load_atlas_commercialization(atlas_bundle))
    Path(output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
