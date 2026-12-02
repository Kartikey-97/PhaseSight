"""Strictly optional local Ollama Q&A triage formatter.

Formats plain-English engineering answers grounded solely in a computed
DiagnosticResult JSON payload. Never alters probabilities, gate decisions, or
abstention states, and degrades gracefully offline when Ollama is not running.
"""

from __future__ import annotations

import json
import os
from typing import Any, Mapping
import urllib.error
import urllib.request

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"


def _deterministic_triage_text(diagnostic_result: Mapping[str, Any], question: str) -> str:
    status = str(diagnostic_result.get("status", "UNKNOWN"))
    phys = diagnostic_result.get("physical_evidence") or {}
    model = diagnostic_result.get("model_evidence") or {}
    rec = str(diagnostic_result.get("recommended_inspection", ""))

    lines = [
        f"Status: {status}",
        (
            f"Observed ΔOrders: Δ1X={phys.get('delta_1x_db')} dB, "
            f"Δ2X={phys.get('delta_2x_db')} dB, "
            f"Δ3X={phys.get('delta_3x_db')} dB, "
            f"ΔHalf={phys.get('delta_half_orders_db')} dB, "
            f"ΔBroadband={phys.get('delta_broadband_db')} dB "
            f"(Tier={phys.get('observability_tier')}, Axis={phys.get('axis_used')})."
        ),
    ]
    cands = model.get("candidate_mechanisms") or []
    if cands:
        top = ", ".join(f"{c.get('label')}: {float(c.get('probability', 0.0)) * 100:.1f}%" for c in cands)
        lines.append(f"Ranked hypotheses: {top}.")
    elif model.get("abstention_reason"):
        lines.append(f"Gate detail: {model['abstention_reason']}")
    if rec:
        lines.append(f"Recommended action: {rec}")
    if question.strip():
        lines.append(f"(Deterministic response for: \"{question.strip()}\")")
    return "\n".join(lines)


def ask_ollama_copilot(
    diagnostic_result: Mapping[str, Any],
    question: str,
    *,
    model: str | None = None,
    ollama_url: str | None = None,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Query a local Ollama server grounded strictly in DiagnosticResult JSON."""
    clean_q = (question or "").strip()
    if not clean_q:
        clean_q = "Summarize these diagnostic measurements and next physical checks."

    target_url = (ollama_url or os.environ.get("OLLAMA_URL") or DEFAULT_OLLAMA_URL).rstrip("/")
    target_model = (model or os.environ.get("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL).strip()
    deterministic_fallback = _deterministic_triage_text(diagnostic_result, clean_q)

    # Compact grounded context containing only measured facts + bounded outputs
    grounded_context = {
        "status": diagnostic_result.get("status"),
        "physical_evidence": diagnostic_result.get("physical_evidence"),
        "model_evidence": diagnostic_result.get("model_evidence"),
        "recommended_inspection": diagnostic_result.get("recommended_inspection"),
    }

    prompt = (
        "You are an industrial rotating machinery vibration engineer explaining PhaseSight optical diagnostic results.\n"
        "STRICT RULES:\n"
        "1. Rely ONLY on the JSON diagnostic measurements below. Do NOT invent frequencies, probabilities, or unmeasured faults.\n"
        "2. If status is MEASUREMENT_REJECTED, OUTSIDE_ENVELOPE, WITHIN_BASELINE, MECHANISM_UNCERTAIN, or UNKNOWN_FAULT_PATTERN, preserve that abstention honestly.\n"
        "3. Cite exact dB deltas and probabilities cleanly in 3-5 concise sentences.\n\n"
        f"DIAGNOSTIC_JSON:\n{json.dumps(grounded_context, indent=2)}\n\n"
        f"ENGINEER_QUESTION: {clean_q}\n"
    )

    body = json.dumps(
        {
            "model": target_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url=f"{target_url}/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            raw_text = resp.read().decode("utf-8")
            payload = json.loads(raw_text)
            answer_text = str(payload.get("response", "")).strip()
            if not answer_text:
                return {
                    "available": False,
                    "model": target_model,
                    "ollama_url": target_url,
                    "answer": f"Local Ollama returned an empty response — showing deterministic engineering triage.\n\n{deterministic_fallback}",
                    "deterministic_fallback": deterministic_fallback,
                }
            return {
                "available": True,
                "model": str(payload.get("model", target_model)),
                "ollama_url": target_url,
                "answer": answer_text,
                "deterministic_fallback": deterministic_fallback,
            }
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
        return {
            "available": False,
            "model": target_model,
            "ollama_url": target_url,
            "answer": f"Local Ollama not running — showing deterministic engineering triage.\n\n{deterministic_fallback}",
            "deterministic_fallback": deterministic_fallback,
            "detail": str(exc),
        }
