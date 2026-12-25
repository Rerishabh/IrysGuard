"""Automated tests for deterministic ProvenanceVerifier (provenance.py)."""

from __future__ import annotations

import copy

from irysguard import ProvenanceVerifier


SAMPLE_DOCS = {
    "report.txt": (
        "Summary:\n"
        "Revenue was   $10.5M   in Q3 2024.\n"
        "Operating   Margin improved to 18.2%."
    ),
    "notes.md": "Customer churn remained below 2.0% across enterprise accounts.",
}


def test_exact_quote_with_character_span() -> None:
    verifier = ProvenanceVerifier(SAMPLE_DOCS)
    entry = {
        "id": "e1",
        "source": {
            "document": "notes.md",
            "evidence": "churn remained below 2.0%",
        },
    }
    res = verifier.verify_entry(entry)
    assert res.status == "verified"
    assert res.reason_code == "exact_match"
    assert res.span is not None
    start, end = res.span
    assert SAMPLE_DOCS["notes.md"][start:end] == "churn remained below 2.0%"
    assert res.matched_text == "churn remained below 2.0%"


def test_whitespace_normalized_quote_and_span() -> None:
    verifier = ProvenanceVerifier(SAMPLE_DOCS)
    entry = {
        "id": "e2",
        "source": {
            "document": "report.txt",
            "evidence": "Revenue was $10.5M in Q3 2024.",
        },
    }
    res = verifier.verify_entry(entry)
    assert res.status == "verified"
    assert res.reason_code == "normalized_match"
    assert res.span is not None
    start, end = res.span
    assert SAMPLE_DOCS["report.txt"][start:end] == "Revenue was   $10.5M   in Q3 2024."


def test_case_insensitive_matching() -> None:
    strict_verifier = ProvenanceVerifier(SAMPLE_DOCS, case_insensitive=False)
    ci_verifier = ProvenanceVerifier(SAMPLE_DOCS, case_insensitive=True)

    entry = {
        "id": "e3",
        "source": {
            "document": "report.txt",
            "evidence": "operating margin improved to 18.2%",
        },
    }
    assert strict_verifier.verify_entry(entry).status == "ungrounded_evidence"

    ci_res = ci_verifier.verify_entry(entry)
    assert ci_res.status == "verified"
    assert ci_res.reason_code == "normalized_case_insensitive_match"
    assert ci_res.matched_text == "Operating   Margin improved to 18.2%"


def test_nonexistent_document_returns_missing_document() -> None:
    verifier = ProvenanceVerifier(SAMPLE_DOCS)
    entry = {
        "id": "e4",
        "source": {
            "document": "phantom.pdf",
            "evidence": "Revenue was $10.5M",
        },
    }
    res = verifier.verify_entry(entry)
    assert res.status == "missing_document"
    assert res.reason_code == "document_not_found"
    assert res.span is None


def test_fabricated_quote_quarantined_as_ungrounded() -> None:
    verifier = ProvenanceVerifier(SAMPLE_DOCS)
    entry = {
        "id": "e5",
        "source": {
            "document": "notes.md",
            "evidence": "Customer churn spiked to 25% in Q4.",
        },
    }
    res = verifier.verify_entry(entry)
    assert res.status == "ungrounded_evidence"
    assert res.reason_code == "evidence_not_found"
    assert res.span is None


def test_missing_or_empty_source_fields() -> None:
    verifier = ProvenanceVerifier(SAMPLE_DOCS)

    r_no_source = verifier.verify_entry({"id": "e6"})
    assert r_no_source.status == "quarantined"
    assert r_no_source.reason_code == "missing_source"

    r_empty_doc = verifier.verify_entry({"id": "e7", "source": {"document": "  ", "evidence": "x"}})
    assert r_empty_doc.status == "quarantined"
    assert r_empty_doc.reason_code == "missing_document_field"

    r_empty_ev = verifier.verify_entry(
        {"id": "e8", "source": {"document": "notes.md", "evidence": "   "}}
    )
    assert r_empty_ev.status == "quarantined"
    assert r_empty_ev.reason_code == "missing_evidence_field"


def test_batch_separation_does_not_mutate_caller_input() -> None:
    verifier = ProvenanceVerifier(SAMPLE_DOCS)
    original_entries = [
        {"id": "e1", "source": {"document": "notes.md", "evidence": "below 2.0%"}, "tags": ["ok"]},
        {"id": "e2", "source": {"document": "notes.md", "evidence": "fabricated"}, "tags": ["bad"]},
        {"id": "e3", "source": {"document": "missing.txt", "evidence": "anything"}},
    ]
    snapshot_before = copy.deepcopy(original_entries)

    batch = verifier.verify_batch(original_entries)
    assert original_entries == snapshot_before
    assert len(batch.verified) == 1
    assert batch.verified[0]["id"] == "e1"
    assert len(batch.quarantined) == 2
    assert [e["id"] for e in batch.quarantined] == ["e2", "e3"]
    assert len(batch.results) == 3

    # Mutating returned copies does not affect caller input
    batch.verified[0]["tags"].append("mutated")
    assert original_entries[0]["tags"] == ["ok"]
