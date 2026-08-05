"""Natural-language design requirements parser tests."""

from __future__ import annotations

from app.llm.requirements import (
    clean_user_text,
    format_requirements_for_prompt,
    parse_requirements,
)


def test_parse_empty_requirements():
    req = parse_requirements("")
    assert req.raw == ""
    assert req.bedroom_count is None
    assert req.intents == []
    assert format_requirements_for_prompt(req) == "n/a"


def test_parse_bedroom_count_open_kitchen_lighting():
    text = "3 bedrooms, open kitchen, improve natural lighting"
    req = parse_requirements(text)
    assert req.bedroom_count == 3
    assert req.open_kitchen is True
    assert req.improve_lighting is True
    assert "target_3_bedrooms" in req.intents
    assert "open_kitchen" in req.intents
    assert "improve_lighting" in req.intents

    formatted = format_requirements_for_prompt(req)
    assert "Target bedrooms: 3" in formatted
    assert "open kitchen" in formatted.lower()
    assert "natural lighting" in formatted.lower()


def test_parse_add_bedroom_and_optimize():
    req = parse_requirements("Add another bedroom", "Optimize this floor plan")
    assert req.add_bedroom is True
    assert req.optimize_layout is True
    assert "add_bedroom" in req.intents
    assert "optimize_layout" in req.intents


def test_parse_br_shorthand():
    req = parse_requirements("4 BR apartment with open-kitchen")
    assert req.bedroom_count == 4
    assert req.open_kitchen is True


def test_parse_vietnamese_apartment_brief():
    text = "Thiết kế căn hộ 100m², 3 phòng ngủ, tối ưu ánh sáng tự nhiên."
    req = parse_requirements(text)
    assert req.bedroom_count == 3
    assert req.area_sqm == 100.0
    assert req.improve_lighting is True
    assert req.optimize_layout is True
    assert "target_3_bedrooms" in req.intents


def test_clean_mangled_translate_prompt():
    mangled = (
        'Optimize th> "Thiết kế căn hộ 100m², 3 phòng ngủ, '
        'tối ưu ánh sáng tự nhiên."is floor plan'
    )
    cleaned = clean_user_text(mangled)
    assert cleaned.startswith("Thiết kế căn hộ")
    req = parse_requirements(mangled)
    assert req.bedroom_count == 3
    assert req.improve_lighting is True
