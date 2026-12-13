"""
Utility modules for HydroAutoScientist.
"""

from hydroautoscientist.utils.llm_logger import (
    log_llm_call,
    get_llm_logs,
    clear_llm_logs,
    save_llm_logs,
    set_llm_log_callback,
)

__all__ = [
    "log_llm_call",
    "get_llm_logs",
    "clear_llm_logs",
    "save_llm_logs",
    "set_llm_log_callback",
]