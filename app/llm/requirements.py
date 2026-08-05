"""Parse natural-language design requirements into structured intents."""

from __future__ import annotations

import html
import re
from typing import Any

from pydantic import BaseModel, Field


class DesignRequirements(BaseModel):
    """Structured design intents extracted from free-text requirements."""

    raw: str = ""
    bedroom_count: int | None = None
    area_sqm: float | None = None
    open_kitchen: bool = False
    improve_lighting: bool = False
    optimize_layout: bool = False
    add_bedroom: bool = False
    intents: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


_BEDROOM_COUNT_RE = re.compile(
    r"(?i)(?:\b(\d+)\s*(?:bed(?:room)?s?|br)\b|"
    r"(\d+)\s*phòng\s*ngủ|"
    r"phòng\s*ngủ\s*[:\-]?\s*(\d+))",
)
_ADD_BEDROOM_RE = re.compile(
    r"(?i)\b(?:add|another|extra|additional)\s+(?:a\s+)?(?:bed(?:room)?|br)\b|"
    r"thêm\s+(?:một\s+)?phòng\s*ngủ",
)
_OPEN_KITCHEN_RE = re.compile(
    r"(?i)\bopen[\s-]?kitchen\b|bếp\s*mở|mở\s*bếp|open[\s-]?plan\s*kitchen",
)
_LIGHTING_RE = re.compile(
    r"(?i)\b(?:natural\s+light(?:ing)?|daylight|improve(?:\s+\w+)?\s+light(?:ing)?|"
    r"more\s+(?:windows?|light(?:ing)?))\b|"
    r"ánh\s*sáng(?:\s*tự\s*nhiên)?|tối\s*ưu\s*ánh\s*sáng|thiên\s*nhiên",
)
_OPTIMIZE_RE = re.compile(
    r"(?i)\b(?:optim(?:ize|ise)|improve\s+(?:the\s+)?(?:layout|floor\s*plan)|compact)\b|"
    r"tối\s*ưu",
)
_AREA_RE = re.compile(
    r"(?i)(\d+(?:[.,]\d+)?)\s*(?:m(?:²|2)|sqm|square\s*meters?|mét\s*vuông)",
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_QUOTED_RE = re.compile(r'["“”]([^"“”]{8,})["“”]')


def clean_user_text(text: str) -> str:
    """Strip translation/HTML artifacts and recover quoted user intent."""
    if not text:
        return ""
    cleaned = html.unescape(text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("\u00a0", " ")
    # Browser translate often injects: Optimize th> "Vietnamese text"is floor plan
    quoted = _QUOTED_RE.findall(cleaned)
    if quoted:
        # Prefer the longest quoted segment (usually the real user request)
        candidate = max((q.strip() for q in quoted), key=len)
        if any(ch.isalpha() for ch in candidate):
            return re.sub(r"\s+", " ", candidate).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def parse_requirements(*texts: str) -> DesignRequirements:
    """Extract structured intents from one or more natural-language strings."""
    parts = [clean_user_text(t) for t in texts if t and str(t).strip()]
    combined = " ".join(p for p in parts if p)
    if not combined:
        return DesignRequirements()

    lower = combined.lower()
    intents: list[str] = []

    bedroom_count: int | None = None
    match = _BEDROOM_COUNT_RE.search(combined)
    if match:
        for group in match.groups():
            if group:
                bedroom_count = max(1, int(group))
                break
        if bedroom_count is not None:
            intents.append(f"target_{bedroom_count}_bedrooms")

    area_sqm: float | None = None
    area_match = _AREA_RE.search(combined)
    if area_match:
        area_sqm = float(area_match.group(1).replace(",", "."))
        intents.append(f"area_{int(area_sqm)}_sqm")

    add_bedroom = bool(_ADD_BEDROOM_RE.search(combined))
    if add_bedroom and "add_bedroom" not in intents:
        intents.append("add_bedroom")

    open_kitchen = bool(_OPEN_KITCHEN_RE.search(combined))
    if open_kitchen:
        intents.append("open_kitchen")

    improve_lighting = bool(_LIGHTING_RE.search(combined))
    if improve_lighting:
        intents.append("improve_lighting")

    optimize_layout = bool(_OPTIMIZE_RE.search(combined)) or (
        not intents and ("optimize" in lower or "optimise" in lower or "tối ưu" in lower)
    )
    if optimize_layout:
        intents.append("optimize_layout")

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique_intents: list[str] = []
    for intent in intents:
        if intent not in seen:
            seen.add(intent)
            unique_intents.append(intent)

    return DesignRequirements(
        raw=combined,
        bedroom_count=bedroom_count,
        area_sqm=area_sqm,
        open_kitchen=open_kitchen,
        improve_lighting=improve_lighting,
        optimize_layout=optimize_layout,
        add_bedroom=add_bedroom,
        intents=unique_intents,
    )


def format_requirements_for_prompt(req: DesignRequirements) -> str:
    """Render structured requirements for LLM planner context."""
    if not req.raw and not req.intents:
        return "n/a"

    lines = [f"Raw text: {req.raw or '(none)'}"]
    if req.area_sqm is not None:
        lines.append(f"Target area: {req.area_sqm:g} m²")
    if req.bedroom_count is not None:
        lines.append(f"Target bedrooms: {req.bedroom_count}")
    if req.add_bedroom:
        lines.append("Action: add a bedroom")
    if req.open_kitchen:
        lines.append("Preference: open kitchen / open plan kitchen-living")
    if req.improve_lighting:
        lines.append("Goal: improve natural lighting / daylight access")
    if req.optimize_layout:
        lines.append("Goal: optimize overall layout and circulation")
    if req.intents:
        lines.append(f"Intents: {', '.join(req.intents)}")
    return "\n".join(lines)
