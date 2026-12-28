import json

import pytest

from cardieval.commercialization import (
    build_commercialization_report,
    load_atlas_commercialization,
    write_commercialization_report,
)


def _bundle(tmp_path):
    product = {
        "record_type": "therapeutic_product",
        "id": "product-cardiamp",
        "name": "CardiAMP",
        "evidence_ids": ["company-update"],
        "delivery_platform_ids": ["delivery-helix"],
        "market_access_records": [{
            "jurisdiction": "JP",
            "regulatory_status": "submission_preparation",
            "reimbursement_status": "not_assessed",
            "commercial_status": "not_available",
            "post_market_evidence_status": "planned",
            "authority": "PMDA",
            "as_of_date": "2026-12-22",
            "evidence_ids": ["company-update"],
            "scope_note": "Company-reported intended filing; not authorization."
        }],
    }
    evidence = {
        "record_type": "evidence",
        "id": "company-update",
        "source_type": "clinical",
        "source_identifier": "SEC 8-K",
        "metadata": {"reporting_status": "company_reported"},
    }
    delivery = {
        "record_type": "delivery_platform",
        "id": "delivery-helix",
        "name": "Helix + Heart3D",
    }
    path = tmp_path / "atlas.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in (product, evidence, delivery)) + "\n", encoding="utf-8")
    return path


def test_market_access_milestones_are_independent(tmp_path):
    milestones = load_atlas_commercialization(_bundle(tmp_path))
    assert len(milestones) == 1
    row = milestones[0]
    assert row.regulatory_status == "submission_preparation"
    assert row.reimbursement_status == "not_assessed"
    assert row.commercial_status == "not_available"
    assert row.source_status == "company_reported"
    assert row.post_market_evidence_status == "planned"
    report = build_commercialization_report(milestones)
    assert report["interpretation_policy"]["no_composite_market_access_score"]
    assert report["interpretation_policy"]["company_reported_status_is_not_regulatory_authorization"]


def test_unlinked_or_missing_delivery_platform_fails_closed(tmp_path):
    path = _bundle(tmp_path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["delivery_platform_ids"] = ["missing-platform"]
    path.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="linked delivery platform not found"):
        load_atlas_commercialization(path)


def test_market_access_evidence_must_be_linked_from_product(tmp_path):
    path = _bundle(tmp_path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["market_access_records"][0]["evidence_ids"] = ["other-evidence"]
    path.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not linked from product"):
        load_atlas_commercialization(path)


def test_cli_report_is_json_serializable(tmp_path):
    source = _bundle(tmp_path)
    output = tmp_path / "commercialization.json"
    report = write_commercialization_report(source, output)
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["milestone_count"] == 1
    assert report["milestones"][0]["jurisdiction"] == "JP"
