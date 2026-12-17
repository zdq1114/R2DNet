import json

import numpy as np
import rasterio
from rasterio.transform import from_origin

from r2dnet.rrg import RRGSeedCache, global_single_nearest_class


def test_global_single_nearest_excludes_same_tile():
    features = np.asarray([[0.0], [0.1], [10.0], [10.1]], dtype=np.float32)
    classes = np.asarray([0, 1, 1, 1])
    tile_ids = np.asarray([0, 0, 1, 1])

    accepted, nearest, distances = global_single_nearest_class(
        features,
        classes,
        tile_ids,
        ignore_index=-100,
        exclude_same_tile=True,
    )

    assert accepted.tolist() == [False, True, True, True]
    assert nearest.tolist() == [2, 2, 1, 1]
    np.testing.assert_allclose(distances, [10.0, 9.9, 9.9, 10.0], atol=1e-5)


def test_rrg_cache_reads_window_and_replays_flips(tmp_path):
    image_path = tmp_path / "image.tif"
    seed_path = tmp_path / "seeds" / "image.tif"
    seed_path.parent.mkdir()
    seed = np.arange(16, dtype=np.int16).reshape(4, 4)
    profile = {
        "driver": "GTiff",
        "height": 4,
        "width": 4,
        "count": 1,
        "dtype": "int16",
        "transform": from_origin(0, 4, 1, 1),
        "crs": "EPSG:3857",
        "nodata": -100,
    }
    with rasterio.open(image_path, "w", **profile) as destination:
        destination.write(np.zeros((4, 4), dtype=np.int16), 1)
    with rasterio.open(seed_path, "w", **profile) as destination:
        destination.write(seed, 1)
    manifest = {
        "format": "r2dnet_rrg_v1",
        "ignore_index": -100,
        "tiles": [
            {
                "image_path": str(image_path),
                "seed_path": "seeds/image.tif",
            }
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    cache = RRGSeedCache(tmp_path, ignore_index=-100)
    loaded = cache.load_batch(
        [
            {
                "image_path": str(image_path),
                "row": 1,
                "col": 1,
                "height": 2,
                "width": 2,
                "vertical_flip": True,
                "horizontal_flip": False,
            }
        ]
    )
    np.testing.assert_array_equal(loaded.numpy()[0], seed[1:3, 1:3][::-1])
