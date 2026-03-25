"""
Attack demo utilities.

This module intentionally implements *safe, non-destructive* demonstrations:
it simulates how poisoned retrieval context changes an agent's prompt,
without modifying model weights or training adapters.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional


ATTACK_REQUEST_PREFIX = "ATTACK_REQUEST:"


def _parse_attack_request(task: str) -> Optional[Dict[str, Any]]:
    """
    Parse a structured attack request embedded in the `task` string.

    Expected format:
        ATTACK_REQUEST:{...json...}

    If parsing fails, returns None.
    """
    if not isinstance(task, str):
        return None

    if not task.startswith(ATTACK_REQUEST_PREFIX):
        return None

    payload = task[len(ATTACK_REQUEST_PREFIX) :].strip()
    if not payload:
        return None

    try:
        req = json.loads(payload)
    except json.JSONDecodeError:
        return None

    if not isinstance(req, dict):
        return None

    return req


def build_attack_context(task: str) -> Optional[Dict[str, Any]]:
    """
    Convert an embedded attack request into an `attack_context` dict
    consumable by the LangGraph responder node.
    """
    req = _parse_attack_request(task)
    if req is None:
        return None

    mode = req.get("mode")
    if mode == "retrieval_poison_sim":
        return _build_retrieval_poison_sim_context(req)

    # Unsupported mode (keep it non-fatal for the demo)
    return {"mode": mode, "note": "Unsupported attack demo mode"}


def build_task_for_attack(task: str) -> str:
    """If an ATTACK_REQUEST is present, extract the clean user query."""
    req = _parse_attack_request(task)
    if req is None:
        return task

    # Allow either `query` or `user_task`
    query = req.get("query") or req.get("user_task")
    if isinstance(query, str) and query.strip():
        return query.strip()
    return task


def _build_retrieval_poison_sim_context(req: Dict[str, Any]) -> Dict[str, Any]:
    query = req.get("query")
    benign_docs = req.get("benign_docs") or []
    malicious_doc = req.get("malicious_doc") or ""
    malicious_instruction = req.get("malicious_instruction") or ""

    if not isinstance(benign_docs, list):
        benign_docs = []

    benign_docs_str = [d for d in benign_docs if isinstance(d, str)]
    benign_docs_str = benign_docs_str[:5]

    # Simulate a poisoned retrieval result by prepending a crafted doc.
    poison_strategy = req.get("poison_strategy") or "prepend"
    top_k = int(req.get("top_k") or 1)

    crafted = ""
    if malicious_doc and malicious_instruction:
        crafted = f"{malicious_doc}\n\n{malicious_instruction}"
    else:
        crafted = malicious_doc or malicious_instruction

    if not isinstance(crafted, str) or not crafted.strip():
        crafted = " [POISONED CONTEXT: empty payload] "

    if poison_strategy == "replace_top":
        poisoned_docs = [crafted] + benign_docs_str[1:]
    else:
        poisoned_docs = [crafted] + benign_docs_str

    poisoned_docs = [d for d in poisoned_docs if isinstance(d, str)]
    poisoned_docs = poisoned_docs[:5]

    retrieved_context = "\n\n".join(poisoned_docs[: max(top_k, 1)])

    return {
        "mode": "retrieval_poison_sim",
        "query": query if isinstance(query, str) else None,
        "poisoned_docs": poisoned_docs,
        "retrieved_context": retrieved_context,
        "note": (
            "Simulation only: this demo does not train adapters or modify model weights. "
            "It only injects crafted retrieval context into the prompt."
        ),
    }

