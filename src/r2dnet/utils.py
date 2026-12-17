"""Reproducibility and checkpoint utilities."""

from __future__ import annotations

import os
import random
import shutil
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import yaml


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(path: str | Path, state: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def save_training_config_snapshot(
    *,
    source_path: str | Path,
    output_dir: str | Path,
    resolved_config: Mapping[str, Any],
) -> tuple[Path, Path]:
    """Save the submitted YAML and a self-contained resolved training snapshot.

    ``config_source.yaml`` preserves exactly the entry-point file supplied on
    the command line. ``config_resolved.yaml`` stores the caller-provided final
    configuration after inheritance, defaults, fair-protocol synchronization,
    and runtime path overrides have been applied.
    """

    source = Path(source_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"training configuration does not exist: {source}")
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    source_snapshot = destination / "config_source.yaml"
    resolved_snapshot = destination / "config_resolved.yaml"

    source_temporary = source_snapshot.with_suffix(".yaml.tmp")
    shutil.copyfile(source, source_temporary)
    os.replace(source_temporary, source_snapshot)

    resolved_temporary = resolved_snapshot.with_suffix(".yaml.tmp")
    with resolved_temporary.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(
            dict(resolved_config),
            stream,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )
    os.replace(resolved_temporary, resolved_snapshot)
    return source_snapshot, resolved_snapshot
