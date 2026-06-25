from pathlib import Path
from typing import Any, Dict

import yaml


def load_prompts(path: str = "config/prompts.yaml") -> Dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
