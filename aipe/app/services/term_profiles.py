"""Prompt guidance for the workbench's built-in extraction profiles."""

import json
import re
from functools import cache
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import AfterValidator

from app.config import get_settings

_BUILTIN = Path(__file__).resolve().parents[1] / "_vendor" / "term_extraction" / "profiles"


def _profile_path(name: str) -> Path:
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name):
        raise ValueError("Invalid extraction profile name")
    directory = get_settings().term_profiles_dir
    if name == "game_zh":
        return _BUILTIN / "game_zh.yaml"
    if directory:
        path = Path(directory) / f"{name}.yaml"
        if path.is_file() and not path.is_symlink():
            return path.resolve()
    raise ValueError("Unknown extraction profile")


def _known_profile(name: str) -> str:
    _profile_path(name)
    return name


ExtractionProfile = Annotated[str, AfterValidator(_known_profile)]


@cache
def _read_profile(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_profile(profile: ExtractionProfile) -> dict:
    return _read_profile(_profile_path(profile))


def profile_prompt(profile: ExtractionProfile, *, translation: bool = False) -> str:
    data = load_profile(profile)
    if translation:
        return "\n\n项目译名规则\n" + "\n".join([data["game_type"], *data["translation_rules"]])

    examples = data["extract_examples"]
    return "\n\n" + "\n".join([
        data["game_type"],
        data["task_description"],
        data["core_principle"],
        "分类从以下列表选择：" + "、".join(data["term_categories"]),
        "收录范围：" + "\n".join(examples["include"]),
        "排除范围：" + "\n".join(examples["exclude"]),
        *data["extraction_notes"],
        "以下示例只说明词界和分类。返回术语时只引用本次输入的 source_index。",
        json.dumps(data["fewshot_examples"], ensure_ascii=False),
    ])
