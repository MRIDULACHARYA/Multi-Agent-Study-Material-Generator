"""Independent specialist verification logic for study notes and quiz items."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from config.settings import get_settings
from src.a2a_specialist.models import (
    A2AItemVerdict,
    A2AVerificationRequest,
    A2AVerificationResponse,
)

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "if", "in", "into", "is", "it", "its", "of",
        "on", "only", "or", "such", "than", "that", "the", "their", "them",
        "then", "these", "this", "to", "what", "when", "where", "which",
        "who", "why", "will", "with",
    }
)
_CITATION_RE = re.compile(r"\[([^,\[\]]+),\s*p\.\s*(\d+)\]")


def _tokenize(text: str) -> set[str]:
    """Extract lowercase content tokens excluding common stopwords."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


def _parse_citation_refs(citations: list[str], source: str = "", page: int | None = None) -> list[tuple[str, int]]:
    """Extract (source, page) pairs from explicit fields and '[file, p. N]' strings."""
    refs: list[tuple[str, int]] = []
    if source and page is not None and page >= 1:
        refs.append((source.strip(), int(page)))
    for cit in citations:
        for match in _CITATION_RE.finditer(cit):
            refs.append((match.group(1).strip(), int(match.group(2))))
    # Deduplicate preserving order
    seen: set[tuple[str, int]] = set()
    unique: list[tuple[str, int]] = []
    for ref in refs:
        if ref not in seen:
            seen.add(ref)
            unique.append(ref)
    return unique


def _overlap_ratio(claim_tokens: set[str], passage_tokens: set[str]) -> float:
    if not claim_tokens:
        return 0.0
    return len(claim_tokens & passage_tokens) / len(claim_tokens)


def verify_heuristic(request: A2AVerificationRequest) -> A2AVerificationResponse:
    """Deterministic evidence-grounding and citation verifier (offline-capable)."""
    passages = request.passages or []
    passage_by_ref: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for p in passages:
        key = (str(p.get("source", "")).strip(), int(p.get("page", 0) or 0))
        passage_by_ref.setdefault(key, []).append(p)

    verdicts: list[A2AItemVerdict] = []
    flagged_ids: list[str] = []

    def _find_best_passage(tokens: set[str]) -> tuple[dict[str, Any] | None, float]:
        best_p: dict[str, Any] | None = None
        best_score = 0.0
        for p in passages:
            score = _overlap_ratio(tokens, _tokenize(str(p.get("content", ""))))
            if score > best_score:
                best_score = score
                best_p = p
        return best_p, best_score

    def _audit_item(
        item_id: str,
        item_type: str,
        claim_text: str,
        cited_refs: list[tuple[str, int]],
        extra_errors: list[str] | None = None,
    ) -> A2AItemVerdict:
        errors = list(extra_errors or [])
        claim_tokens = _tokenize(claim_text)

        if not passages:
            return A2AItemVerdict(
                item_id=item_id,
                item_type=item_type,  # type: ignore[arg-type]
                verdict="UNSUPPORTED",
                citation_valid=False,
                answer_accurate=False,
                relevant_sources=[],
                supporting_evidence="",
                reasoning="No RAG source passages were supplied for verification.",
                recommended_action="REJECT",
            )

        matched_passages: list[dict[str, Any]] = []
        for ref in cited_refs:
            matched_passages.extend(passage_by_ref.get(ref, []))

        citation_valid = bool(cited_refs) and bool(matched_passages)
        if not cited_refs:
            errors.append("Missing source and page citation.")
        elif not matched_passages:
            missing_str = ", ".join(f"[{s}, p. {pg}]" for s, pg in cited_refs)
            errors.append(f"Cited reference(s) {missing_str} not found in retrieved RAG passages.")

        if matched_passages:
            combined_text = "\n".join(str(p.get("content", "")) for p in matched_passages)
            cited_score = _overlap_ratio(claim_tokens, _tokenize(combined_text))
            best_cited = max(
                matched_passages,
                key=lambda p: _overlap_ratio(claim_tokens, _tokenize(str(p.get("content", "")))),
            )
            evidence_snippet = str(best_cited.get("content", ""))[:260]
            relevant_sources = [f"{s}, p. {pg}" for s, pg in cited_refs if (s, pg) in passage_by_ref]
        else:
            cited_score = 0.0
            evidence_snippet = ""
            relevant_sources = []

        best_global_p, global_score = _find_best_passage(claim_tokens)
        if not relevant_sources and best_global_p is not None and global_score >= 0.30:
            relevant_sources = [f"{best_global_p.get('source')}, p. {best_global_p.get('page')}"]
            evidence_snippet = str(best_global_p.get("content", ""))[:260]

        if errors and (not citation_valid or cited_score < 0.25):
            verdict_status = "PARTIALLY_SUPPORTED" if global_score >= 0.35 else "UNSUPPORTED"
            action = "REVISE" if verdict_status == "PARTIALLY_SUPPORTED" else "REJECT"
            reasoning = " ".join(errors)
            if verdict_status == "UNSUPPORTED":
                reasoning += f" Claim shows insufficient grounding in retrieved passages (overlap={cited_score:.2f})."
            else:
                reasoning += (
                    f" Content partially matches retrieved passage(s) ({', '.join(relevant_sources)}), "
                    "but citation or answer details require correction."
                )
            return A2AItemVerdict(
                item_id=item_id,
                item_type=item_type,  # type: ignore[arg-type]
                verdict=verdict_status,
                citation_valid=citation_valid,
                answer_accurate=False if cited_score < 0.25 else True,
                relevant_sources=relevant_sources,
                supporting_evidence=evidence_snippet,
                reasoning=reasoning,
                recommended_action=action,
            )

        if cited_score >= 0.30 and not errors:
            return A2AItemVerdict(
                item_id=item_id,
                item_type=item_type,  # type: ignore[arg-type]
                verdict="SUPPORTED",
                citation_valid=True,
                answer_accurate=True,
                relevant_sources=relevant_sources,
                supporting_evidence=evidence_snippet,
                reasoning=(
                    f"Verified against {', '.join(relevant_sources)} "
                    f"(evidence token overlap={cited_score:.2f})."
                ),
                recommended_action="KEEP",
            )

        # Citation points to a real passage, but claim overlap is weak or has minor issues
        verdict_status = "PARTIALLY_SUPPORTED" if cited_score >= 0.15 else "UNSUPPORTED"
        action = "REVISE" if verdict_status == "PARTIALLY_SUPPORTED" else "REJECT"
        return A2AItemVerdict(
            item_id=item_id,
            item_type=item_type,  # type: ignore[arg-type]
            verdict=verdict_status,
            citation_valid=citation_valid,
            answer_accurate=cited_score >= 0.20,
            relevant_sources=relevant_sources,
            supporting_evidence=evidence_snippet,
            reasoning=(
                f"Low factual overlap ({cited_score:.2f}) with cited passage(s) "
                f"{', '.join(relevant_sources) or 'none'}. "
                + (" ".join(errors) if errors else "Recommend revising to match source text closely.")
            ),
            recommended_action=action,
        )

    # 1. Audit study note sections
    for idx, section in enumerate(request.study_notes.get("sections", []), start=1):
        sec_id = str(section.get("section_id") or f"NOTE-{idx}")
        citations = list(section.get("citations") or [])
        refs = _parse_citation_refs(citations)
        claim = " ".join(
            [
                str(section.get("heading", "")),
                str(section.get("explanation", "")),
                " ".join(section.get("key_points", [])),
            ]
        )
        verdict = _audit_item(sec_id, "note_section", claim, refs)
        verdicts.append(verdict)
        if verdict.verdict != "SUPPORTED":
            flagged_ids.append(sec_id)

    # 2. Audit MCQs
    for idx, mcq in enumerate(request.quiz.get("mcqs", []), start=1):
        q_id = str(mcq.get("question_id") or f"MCQ-{idx}")
        options = [str(o) for o in mcq.get("options", [])]
        correct = str(mcq.get("correct_answer", ""))
        extra_errors: list[str] = []
        if len(options) != 4:
            extra_errors.append(f"MCQ must have 4 options, found {len(options)}.")
        if correct and options and correct not in options:
            extra_errors.append("correct_answer does not match any of the 4 MCQ options.")

        refs = _parse_citation_refs(
            [str(mcq.get("citation", ""))] if mcq.get("citation") else [],
            source=str(mcq.get("source", "")),
            page=mcq.get("page"),
        )
        claim = " ".join(
            [
                str(mcq.get("question", "")),
                correct,
                str(mcq.get("explanation", "")),
            ]
        )
        verdict = _audit_item(q_id, "mcq", claim, refs, extra_errors=extra_errors)
        verdicts.append(verdict)
        if verdict.verdict != "SUPPORTED":
            flagged_ids.append(q_id)

    # 3. Audit descriptive questions
    for idx, desc in enumerate(request.quiz.get("descriptive_questions", []), start=1):
        d_id = str(desc.get("question_id") or f"DESC-{idx}")
        refs = _parse_citation_refs(
            [str(desc.get("citation", ""))] if desc.get("citation") else [],
            source=str(desc.get("source", "")),
            page=desc.get("page"),
        )
        claim = " ".join(
            [
                str(desc.get("question", "")),
                str(desc.get("model_answer", "")),
                " ".join(desc.get("grading_points", [])),
            ]
        )
        verdict = _audit_item(d_id, "descriptive", claim, refs)
        verdicts.append(verdict)
        if verdict.verdict != "SUPPORTED":
            flagged_ids.append(d_id)

    overall_status = "NEEDS_REVISION" if flagged_ids else "APPROVED"
    supported_count = sum(1 for v in verdicts if v.verdict == "SUPPORTED")
    summary = (
        f"A2A Specialist audited {len(verdicts)} items: "
        f"{supported_count} SUPPORTED, {len(flagged_ids)} flagged ({', '.join(flagged_ids) or 'none'})."
    )
    return A2AVerificationResponse(
        mode_used="heuristic",
        overall_status=overall_status,
        item_verdicts=verdicts,
        flagged_item_ids=flagged_ids,
        summary=summary,
    )


def verify_with_groq(request: A2AVerificationRequest) -> A2AVerificationResponse:
    """Use Groq (openai/gpt-oss-120b) as an independent fact-checking specialist over RAG passages."""
    from src.llm.groq_factory import invoke_groq_structured

    compact_passages = [
        {
            "source": p.get("source"),
            "page": p.get("page"),
            "content": p.get("content", ""),
        }
        for p in request.passages
    ]
    prompt = (
        "You are an Academic Evidence & Citation Verification Specialist (A2A protocol).\n"
        "Audit every study-note section (NOTE-*), MCQ (MCQ-*), and descriptive question (DESC-*) "
        "against ONLY the RAG passages below.\n"
        "- Classify each item as SUPPORTED, PARTIALLY_SUPPORTED, or UNSUPPORTED.\n"
        "- Verify source filename + page exist in passages and support the item.\n"
        "- Set recommended_action to KEEP, REVISE, or REJECT.\n"
        "- List every non-SUPPORTED item_id in flagged_item_ids and set overall_status.\n"
        "- Keep reasoning and summary concise (1 sentence per item).\n\n"
        f"TOPIC: {request.topic}\n"
        f"RAG PASSAGES: {json.dumps(compact_passages, ensure_ascii=False)}\n"
        f"STUDY NOTES: {json.dumps(request.study_notes, ensure_ascii=False)}\n"
        f"QUIZ: {json.dumps(request.quiz, ensure_ascii=False)}\n"
    )
    result = invoke_groq_structured(
        prompt,
        A2AVerificationResponse,
        system_prompt="You are a strict academic evidence and citation verification specialist. Return valid JSON.",
        temperature=0.0,
    )
    parsed = (
        result
        if isinstance(result, A2AVerificationResponse)
        else A2AVerificationResponse.model_validate(result)
    )
    parsed.mode_used = "groq"
    parsed.protocol = "A2A"
    return parsed


def run_specialist_verification(request: A2AVerificationRequest) -> A2AVerificationResponse:
    """Run independent specialist verification in groq, heuristic, or auto mode."""
    mode = request.verification_mode
    env_override = os.getenv("A2A_VERIFIER_MODE", "").strip().lower()
    if mode == "auto" and env_override in {"groq", "heuristic"}:
        mode = env_override  # type: ignore[assignment]

    if mode == "heuristic":
        return verify_heuristic(request)

    if mode == "groq":
        return verify_with_groq(request)

    # Auto mode: use Groq when a real key is available, otherwise deterministic grounding verifier.
    key = get_settings().groq_api_key or os.getenv("GROQ_API_KEY", "")
    if key and key not in {"your_groq_api_key_here", "dummy-test-key"}:
        try:
            return verify_with_groq(request)
        except Exception:
            # Never crash verification on transient model parsing errors; fall back with audit note.
            fallback = verify_heuristic(request)
            fallback.summary = f"[Groq fallback -> heuristic] {fallback.summary}"
            return fallback

    return verify_heuristic(request)
