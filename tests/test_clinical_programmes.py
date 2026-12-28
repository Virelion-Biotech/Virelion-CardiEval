import json

import pytest

from cardieval.clinical_programmes import (
    build_trial_milestone_report,
    load_atlas_trial_milestones,
    write_trial_milestone_report,
)


def _bundle(tmp_path):
    product = {
        "record_type": "therapeutic_product",
        "id": "product-cardiamp",
        "name": "CardiAMP",
        "evidence_ids": ["company-update"],
    }
    evidence = {
        "record_type": "evidence",
        "id": "company-update",
        "context": {
            "clinical_programme_milestone": {
                "program_id": "cardiamp-hf-ii",
                "product_id": "product-cardiamp",
                "study_name": "CardiAMP Heart Failure II",
                "study_id": None,
                "milestone_type": "study_enrolment",
                "status": "enrolling",
                "sites_count_reported": 4,
                "patient_randomization_reported": True,
                "as_of_date": "2026-12-22",
                "outcome_results": "not_reported",
                "endpoint_watchlist": [
                    "LVEF and ventricular remodelling",
                    "functional outcomes",
                    "heart-failure hospitalizations",
                    "treatment-related adverse events",
                ],
                "interpretation_note": "Company-reported enrolment milestone; no outcome data."
            }
        },
    }
    path = tmp_path / "atlas.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in (product, evidence)) + "\n", encoding="utf-8")
    return path


def test_trial_development_status_is_distinct_from_outcomes(tmp_path):
    milestones = load_atlas_trial_milestones(_bundle(tmp_path))
    assert len(milestones) == 1
    milestone = milestones[0]
    assert milestone.status == "enrolling"
    assert milestone.sites_count_reported == 4
    assert milestone.patient_randomization_reported is True
    assert milestone.outcome_results_status == "not_reported"
    assert "LVEF and ventricular remodelling" in milestone.endpoint_watchlist
    report = build_trial_milestone_report(milestones)
    assert report["interpretation_policy"]["development_milestones_are_not_trial_outcomes"]


def test_trial_milestone_must_link_to_product_evidence(tmp_path):
    path = _bundle(tmp_path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["evidence_ids"] = []
    path.write_text("\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not linked from product"):
        load_atlas_trial_milestones(path)


def test_trial_milestone_report_writer(tmp_path):
    source = _bundle(tmp_path)
    output = tmp_path / "trial-milestones.json"
    report = write_trial_milestone_report(source, output)
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["milestone_count"] == 1
    assert report["milestones"][0]["program_id"] == "cardiamp-hf-ii"
