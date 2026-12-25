"""Deterministic, zero-LLM source provenance verification."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

ProvenanceStatus = Literal[
    "verified",
    "quarantined",
    "missing_document",
    "ungrounded_evidence",
]


@dataclass(frozen=True, slots=True)
class ProvenanceResult:
    """Structured provenance verification outcome for a single entry."""

    entry_id: str | None
    status: ProvenanceStatus
    reason_code: str
    document: str
    evidence: str
    span: tuple[int, int] | None = None
    matched_text: str | None = None


@dataclass(frozen=True, slots=True)
class ProvenanceBatchResult:
    """Non-mutating batch separation of verified vs. quarantined entries."""

    verified: list[dict[str, Any]]
    quarantined: list[dict[str, Any]]
    results: list[ProvenanceResult]


def _normalize_with_offsets(text: str) -> tuple[str, list[int], list[int]]:
    """Collapse whitespace runs in *text* while mapping normalized indices to original spans.

    Returns ``(normalized_text, orig_starts, orig_ends)`` where ``orig_starts[i]``
    and ``orig_ends[i]`` are the inclusive original character indices for character
    ``i`` of ``normalized_text``.
    """
    norm_chars: list[str] = []
    orig_starts: list[int] = []
    orig_ends: list[int] = []

    i = 0
    n = len(text)
    while i < n and text[i].isspace():
        i += 1

    while i < n:
        ch = text[i]
        if ch.isspace():
            ws_start = i
            while i < n and text[i].isspace():
                i += 1
            if i < n:
                norm_chars.append(" ")
                orig_starts.append(ws_start)
                orig_ends.append(i - 1)
        else:
            norm_chars.append(ch)
            orig_starts.append(i)
            orig_ends.append(i)
            i += 1

    return "".join(norm_chars), orig_starts, orig_ends


class ProvenanceVerifier:
    """Deterministic verifier checking that entry evidence is grounded in ingested documents."""

    def __init__(
        self,
        documents: Mapping[str, str],
        *,
        case_insensitive: bool = False,
    ) -> None:
        self.documents: dict[str, str] = {str(k): str(v) for k, v in documents.items()}
        self.case_insensitive = case_insensitive
        self._norm_cache: dict[str, tuple[str, list[int], list[int]]] = {}

    def _get_normalized(self, doc_name: str) -> tuple[str, list[int], list[int]]:
        if doc_name not in self._norm_cache:
            self._norm_cache[doc_name] = _normalize_with_offsets(self.documents[doc_name])
        return self._norm_cache[doc_name]

    def verify_entry(self, entry: Mapping[str, Any]) -> ProvenanceResult:
        """Verify an entry's ``source.document`` and ``source.evidence`` deterministically."""
        raw_id = entry.get("id")
        entry_id = str(raw_id) if raw_id is not None else None

        source = entry.get("source")
        if not isinstance(source, Mapping):
            return ProvenanceResult(
                entry_id=entry_id,
                status="quarantined",
                reason_code="missing_source",
                document="",
                evidence="",
            )

        raw_doc = source.get("document")
        doc_name = str(raw_doc).strip() if isinstance(raw_doc, str) else ""
        if not doc_name:
            return ProvenanceResult(
                entry_id=entry_id,
                status="quarantined",
                reason_code="missing_document_field",
                document="",
                evidence="",
            )

        raw_ev = source.get("evidence")
        evidence = str(raw_ev).strip() if isinstance(raw_ev, str) else ""
        if doc_name not in self.documents:
            return ProvenanceResult(
                entry_id=entry_id,
                status="missing_document",
                reason_code="document_not_found",
                document=doc_name,
                evidence=evidence,
            )

        if not evidence:
            return ProvenanceResult(
                entry_id=entry_id,
                status="quarantined",
                reason_code="missing_evidence_field",
                document=doc_name,
                evidence="",
            )

        doc_text = self.documents[doc_name]

        # 1. Exact substring match (preserving exact character offsets)
        raw_ev_str = str(raw_ev)
        exact_idx = doc_text.find(raw_ev_str)
        if exact_idx != -1:
            end_idx = exact_idx + len(raw_ev_str)
            return ProvenanceResult(
                entry_id=entry_id,
                status="verified",
                reason_code="exact_match",
                document=doc_name,
                evidence=raw_ev_str,
                span=(exact_idx, end_idx),
                matched_text=doc_text[exact_idx:end_idx],
            )

        # 2. Whitespace-normalized (and optionally case-insensitive) match
        norm_doc, orig_starts, orig_ends = self._get_normalized(doc_name)
        norm_ev = " ".join(evidence.split())
        if not norm_ev:
            return ProvenanceResult(
                entry_id=entry_id,
                status="quarantined",
                reason_code="missing_evidence_field",
                document=doc_name,
                evidence="",
            )

        haystack = norm_doc.lower() if self.case_insensitive else norm_doc
        needle = norm_ev.lower() if self.case_insensitive else norm_ev
        norm_idx = haystack.find(needle)
        if norm_idx != -1:
            start = orig_starts[norm_idx]
            end = orig_ends[norm_idx + len(needle) - 1] + 1
            reason = (
                "normalized_case_insensitive_match"
                if self.case_insensitive
                else "normalized_match"
            )
            return ProvenanceResult(
                entry_id=entry_id,
                status="verified",
                reason_code=reason,
                document=doc_name,
                evidence=evidence,
                span=(start, end),
                matched_text=doc_text[start:end],
            )

        return ProvenanceResult(
            entry_id=entry_id,
            status="ungrounded_evidence",
            reason_code="evidence_not_found",
            document=doc_name,
            evidence=evidence,
        )

    def verify_batch(self, entries: Sequence[Mapping[str, Any]]) -> ProvenanceBatchResult:
        """Verify a sequence of entries and separate verified vs. quarantined copies.

        Does not mutate the caller's input entries.
        """
        verified: list[dict[str, Any]] = []
        quarantined: list[dict[str, Any]] = []
        results: list[ProvenanceResult] = []

        for entry in entries:
            res = self.verify_entry(entry)
            results.append(res)
            cloned = copy.deepcopy(dict(entry))
            if res.status == "verified":
                verified.append(cloned)
            else:
                quarantined.append(cloned)

        return ProvenanceBatchResult(
            verified=verified,
            quarantined=quarantined,
            results=results,
        )
