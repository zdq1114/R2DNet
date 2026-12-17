from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

from r2dnet.utils import save_training_config_snapshot


class TrainingConfigSnapshotTests(unittest.TestCase):
    def test_source_and_resolved_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.yaml"
            source.write_text("base_config: base.yaml\nmodel: {name: demo}\n", encoding="utf-8")
            output = root / "run"
            source_snapshot, resolved_snapshot = save_training_config_snapshot(
                source_path=source,
                output_dir=output,
                resolved_config={
                    "model": {"name": "demo", "width": 64},
                    "train": {"epochs": 100},
                },
            )
            self.assertEqual(source_snapshot.read_text(encoding="utf-8"), source.read_text(encoding="utf-8"))
            with resolved_snapshot.open(encoding="utf-8") as stream:
                resolved = yaml.safe_load(stream)
            self.assertEqual(resolved["model"], {"name": "demo", "width": 64})
            self.assertEqual(resolved["train"]["epochs"], 100)


if __name__ == "__main__":
    unittest.main()
