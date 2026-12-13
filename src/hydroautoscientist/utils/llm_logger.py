"""
LLM Logging utility for debugging and transparency.

Records LLM inputs and outputs for debugging and analysis.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable

# Global log storage
_llm_logs: List[Dict[str, Any]] = []
_log_callback: Optional[Callable[[str], None]] = None


def set_llm_log_callback(callback: Optional[Callable[[str], None]]) -> None:
    """Set a callback function for LLM logging."""
    global _log_callback
    _log_callback = callback


def log_llm_call(
    provider: str,
    model: str,
    messages: List[Dict[str, str]],
    response: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Log an LLM call.

    Parameters
    ----------
    provider : str
        LLM provider name (e.g., "deepseek").
    model : str
        Model name.
    messages : List[Dict[str, str]]
        Input messages.
    response : str
        Output response.
    metadata : Optional[Dict[str, Any]]
        Additional metadata (temperature, tokens, etc.).
    """
    global _llm_logs, _log_callback

    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "provider": provider,
        "model": model,
        "input": {
            "messages": messages,
        },
        "output": response,
        "metadata": metadata or {},
    }

    _llm_logs.append(log_entry)

    # Optional task-local journal survives budget termination before the final
    # debug export. Reuse the same format and timestamp for cost deduplication.
    event_path = os.environ.get("HAS_LLM_EVENT_LOG")
    if event_path:
        path = Path(event_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(_format_log_entry(log_entry) + "\n")

    # Call callback if set
    if _log_callback:
        try:
            # Format for callback
            formatted = _format_log_entry(log_entry)
            _log_callback(formatted)
        except Exception:
            pass


def _format_log_entry(entry: Dict[str, Any]) -> str:
    """Format a log entry for display."""
    lines = [
        f"=== LLM Call [{entry['timestamp']}] ===",
        f"Provider: {entry['provider']}, Model: {entry['model']}",
        "",
        "--- Input Messages ---",
    ]

    for msg in entry["input"]["messages"]:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        # Truncate long content
        if len(content) > 500:
            content = content[:500] + "...(truncated)"
        lines.append(f"[{role.upper()}]: {content}")

    lines.extend([
        "",
        "--- Output ---",
    ])

    output = entry["output"]
    if len(output) > 1000:
        output = output[:1000] + "...(truncated)"
    lines.append(output)

    if entry.get("metadata"):
        lines.extend([
            "",
            "--- Metadata ---",
            json.dumps(entry["metadata"], indent=2, ensure_ascii=False),
        ])

    lines.append("")
    return "\n".join(lines)


def get_llm_logs() -> List[Dict[str, Any]]:
    """Get all LLM logs."""
    return _llm_logs.copy()


def clear_llm_logs() -> None:
    """Clear all LLM logs."""
    global _llm_logs
    _llm_logs = []


def save_llm_logs(log_path: Path, append: bool = False) -> Path:
    """
    Save LLM logs to a file.

    Parameters
    ----------
    log_path : Path
        Path to save the log file.

    Returns
    -------
    Path
        Path to the saved log file.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "=== LLM Interaction Logs ===",
        f"Total calls: {len(_llm_logs)}",
        "",
    ]

    for entry in _llm_logs:
        lines.append(_format_log_entry(entry))

    mode = "a" if append and log_path.exists() else "w"
    with open(log_path, mode, encoding="utf-8") as f:
        if mode == "a":
            f.write("\n\n=== Resumed LLM Interaction Logs ===\n")
        f.write("\n".join(lines))

    return log_path
