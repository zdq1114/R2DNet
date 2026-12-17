"""Offline global reliable-region (RRG) cache utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from scipy.spatial import cKDTree


def global_single_nearest_class(
    features: np.ndarray,
    classes: np.ndarray,
    tile_ids: np.ndarray,
    *,
    ignore_index: int,
    exclude_same_tile: bool = True,
    query_chunk_size: int = 65_536,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select regions whose exact global 1-NN has the same coarse class.

    Only regions carrying a valid coarse class enter the reference bank. When
    ``exclude_same_tile`` is enabled, candidates from the query region's source
    tile are skipped. Neighbor lists are expanded until the first admissible
    candidate is found, so this remains exact single-neighbor selection rather
    than a truncated or approximate search.
    """

    features = np.asarray(features, dtype=np.float64)
    classes = np.asarray(classes, dtype=np.int64)
    tile_ids = np.asarray(tile_ids, dtype=np.int64)
    if features.ndim != 2:
        raise ValueError("features must have shape [N,D]")
    if classes.shape != (features.shape[0],) or tile_ids.shape != classes.shape:
        raise ValueError("features/classes/tile_ids have inconsistent shapes")
    if query_chunk_size < 1:
        raise ValueError("query_chunk_size must be positive")

    valid_global = np.flatnonzero(classes != ignore_index)
    accepted = np.zeros(features.shape[0], dtype=bool)
    nearest_global = np.full(features.shape[0], -1, dtype=np.int64)
    nearest_distance = np.full(features.shape[0], np.inf, dtype=np.float64)
    if valid_global.size < 2:
        return accepted, nearest_global, nearest_distance
    if exclude_same_tile and np.unique(tile_ids[valid_global]).size < 2:
        raise ValueError("exclude_same_tile requires at least two tiles with valid regions")

    bank_features = features[valid_global]
    bank_tiles = tile_ids[valid_global]
    tree = cKDTree(bank_features)
    bank_size = bank_features.shape[0]

    for start in range(0, bank_size, query_chunk_size):
        stop = min(start + query_chunk_size, bank_size)
        query = bank_features[start:stop]
        query_tiles = bank_tiles[start:stop]
        local_query_ids = np.arange(start, stop, dtype=np.int64)
        unresolved = np.ones(stop - start, dtype=bool)
        chosen_bank = np.full(stop - start, -1, dtype=np.int64)
        chosen_distance = np.full(stop - start, np.inf, dtype=np.float64)
        neighbor_count = min(8 if exclude_same_tile else 2, bank_size)

        while np.any(unresolved):
            distances, neighbors = tree.query(
                query[unresolved], k=neighbor_count, workers=-1
            )
            if neighbor_count == 1:
                distances = distances[:, None]
                neighbors = neighbors[:, None]
            unresolved_positions = np.flatnonzero(unresolved)
            for row, output_position in enumerate(unresolved_positions):
                candidates = np.atleast_1d(neighbors[row]).astype(np.int64, copy=False)
                candidate_distances = np.atleast_1d(distances[row])
                allowed = candidates != local_query_ids[output_position]
                if exclude_same_tile:
                    allowed &= bank_tiles[candidates] != query_tiles[output_position]
                first = np.flatnonzero(allowed)
                if first.size:
                    selected = int(first[0])
                    chosen_bank[output_position] = candidates[selected]
                    chosen_distance[output_position] = candidate_distances[selected]
                    unresolved[output_position] = False
            if not np.any(unresolved):
                break
            if neighbor_count >= bank_size:
                raise RuntimeError("no admissible global neighbor found for some regions")
            neighbor_count = min(bank_size, neighbor_count * 2)

        query_global = valid_global[start:stop]
        neighbor_global = valid_global[chosen_bank]
        nearest_global[query_global] = neighbor_global
        nearest_distance[query_global] = chosen_distance
        accepted[query_global] = classes[query_global] == classes[neighbor_global]

    return accepted, nearest_global, nearest_distance


class RRGSeedCache:
    """Read aligned offline seed rasters for online random-chip training."""

    def __init__(self, cache_dir: str | Path, *, ignore_index: int) -> None:
        candidate = Path(cache_dir).expanduser()
        project_root = Path(__file__).resolve().parents[2]
        self.cache_dir = (
            candidate.resolve()
            if candidate.is_absolute()
            else (project_root / candidate).resolve()
        )
        manifest_path = self.cache_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"RRG cache manifest not found: {manifest_path}")
        with manifest_path.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        if manifest.get("format") != "r2dnet_rrg_v1":
            raise ValueError(f"unsupported RRG cache format in {manifest_path}")
        manifest_ignore = int(manifest["ignore_index"])
        if manifest_ignore != int(ignore_index):
            raise ValueError(
                f"RRG cache ignore_index={manifest_ignore} does not match training {ignore_index}"
            )
        self.ignore_index = int(ignore_index)
        self.seed_by_image = {
            str(Path(entry["image_path"]).expanduser().resolve()):
            (self.cache_dir / entry["seed_path"]).resolve()
            for entry in manifest["tiles"]
        }

    def load_batch(self, metadata: Sequence[dict[str, Any]]) -> torch.Tensor:
        seeds: list[torch.Tensor] = []
        for item in metadata:
            image_path = str(Path(item["image_path"]).expanduser().resolve())
            try:
                seed_path = self.seed_by_image[image_path]
            except KeyError as exc:
                raise KeyError(f"image is absent from RRG cache: {image_path}") from exc
            window = Window(
                int(item["col"]), int(item["row"]), int(item["width"]), int(item["height"])
            )
            with rasterio.open(seed_path) as source:
                seed = source.read(1, window=window).astype(np.int64, copy=False)
            expected_shape = (int(item["height"]), int(item["width"]))
            if seed.shape != expected_shape:
                raise ValueError(
                    f"cached seed window has shape {seed.shape}, expected {expected_shape}: {seed_path}"
                )
            if bool(item.get("vertical_flip", False)):
                seed = seed[::-1, :]
            if bool(item.get("horizontal_flip", False)):
                seed = seed[:, ::-1]
            seeds.append(torch.from_numpy(np.ascontiguousarray(seed)).long())
        return torch.stack(seeds)
