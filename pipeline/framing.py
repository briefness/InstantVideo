"""Editorial framing classification shared across planning and camera contracts."""
from __future__ import annotations


def classify_framing(value: object) -> str | None:
    """Normalize editorial shot-size language for every plan consumer."""
    text = str(value or "").strip().lower().replace("_", " ").replace("-", " ")
    if any(marker in text for marker in (
        "extreme close", "medium close", "close up", "close shot",
        "close framing", "macro", "特写", "近景",
    )):
        return "close_detail"
    if any(marker in text for marker in (
        "medium", "mid shot", "waist", "full body", "full shot", "中景", "全身",
    )):
        return "medium"
    if any(marker in text for marker in (
        "extreme wide", "wide", "long shot", "establishing", "远景", "全景",
    )):
        return "wide"
    if any(marker in text for marker in ("detail", "细节")):
        return "close_detail"
    return None
