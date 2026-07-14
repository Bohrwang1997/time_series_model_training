"""Registry access for model templates and extension metadata."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from registries import get_model_template, list_extensions, list_model_templates


CONFIG_ROOT = PROJECT_ROOT / "configs" / "model_templates"


def load_model_catalog() -> list[dict]:
    """Load model templates from registry and local override files."""

    templates = list_model_templates()
    if CONFIG_ROOT.exists():
        overrides = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in CONFIG_ROOT.glob("*.json")}
        for template in templates:
            if template["name"] in overrides:
                template["defaults"].update(overrides[template["name"]].get("defaults", {}))
    return templates


def load_model_template(name: str) -> dict:
    """Load one model template with local overrides."""

    template = get_model_template(name)
    override_path = CONFIG_ROOT / f"{name}.json"
    if override_path.exists():
        override = json.loads(override_path.read_text(encoding="utf-8"))
        template["defaults"].update(override.get("defaults", {}))
        template["ranges"] = override.get("ranges", {})
    return template


def load_extensions() -> list[dict]:
    """Load extension metadata."""

    return list_extensions()
