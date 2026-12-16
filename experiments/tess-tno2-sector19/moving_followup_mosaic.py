"""Assemble aligned TESScut tiles into pre-binned rectangular mosaic scan inputs."""

import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from gaia_starfield import load_tess_cutout, sha256_file


def compact_write(payload, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def tile_raw_origin(header):
    """Return the zero-based parent-FFI x/y origin encoded in TESScut raw-axis WCS."""
    x0 = float(header["1CRV4P"]) - float(header["1CRP4P"])
    y0 = float(header["2CRV4P"]) - float(header["2CRP4P"])
    if abs(x0 - round(x0)) > 1e-6 or abs(y0 - round(y0)) > 1e-6:
        raise ValueError(f"TESScut raw origin is not integer-aligned: {(x0, y0)}")
    return int(round(x0)), int(round(y0))


def load_binned_tile(path, bin_hours=3.0):
    path = Path(path)
    with fits.open(path, memmap=True) as hdul:
        x0, y0 = tile_raw_origin(hdul[1].header)
        sector = int(hdul[0].header.get("SECTOR", hdul[1].header.get("SECTOR", 0)))
    flux, time, wcs, meta = load_tess_cutout(path, bin_hours=bin_hours)
    return {
        "path": path,
        "sha256": sha256_file(path),
        "x0": x0,
        "y0": y0,
        "flux": flux,
        "time": time,
        "wcs": wcs,
        "sector": sector,
        "meta": meta,
    }


def mosaic_wcs_from_tiles(tiles, min_x, min_y, width, height):
    center_x = min_x + 0.5 * (width - 1)
    center_y = min_y + 0.5 * (height - 1)
    reference = min(
        tiles,
        key=lambda tile: (tile["x0"] + 0.5 * (tile["flux"].shape[2] - 1) - center_x) ** 2
        + (tile["y0"] + 0.5 * (tile["flux"].shape[1] - 1) - center_y) ** 2,
    )
    wcs = reference["wcs"].deepcopy()
    wcs.wcs.crpix[0] += float(reference["x0"] - min_x)
    wcs.wcs.crpix[1] += float(reference["y0"] - min_y)
    return wcs, int(tiles.index(reference))


def wcs_consistency_metrics(tiles, mosaic_wcs, min_x, min_y):
    errors = []
    for tile in tiles:
        ny, nx = tile["flux"].shape[1:]
        samples = [
            (0.0, 0.0), ((nx - 1) / 2, (ny - 1) / 2), (nx - 1.0, ny - 1.0),
            (0.0, ny - 1.0), (nx - 1.0, 0.0),
        ]
        for local_x, local_y in samples:
            mosaic_x = tile["x0"] + local_x - min_x
            mosaic_y = tile["y0"] + local_y - min_y
            sky_mosaic = mosaic_wcs.all_pix2world([[mosaic_x, mosaic_y]], 0)[0]
            back = tile["wcs"].all_world2pix([sky_mosaic], 0)[0]
            errors.append(float(np.hypot(back[0] - local_x, back[1] - local_y)))
    return {
        "max_pixel_error": float(np.max(errors)),
        "rms_pixel_error": float(np.sqrt(np.mean(np.asarray(errors) ** 2))),
        "sample_count": int(len(errors)),
    }


def stitch_binned_tiles(tiles):
    if not tiles:
        raise ValueError("cannot stitch an empty tile list")
    reference_time = tiles[0]["time"]
    sectors = {tile["sector"] for tile in tiles}
    if len(sectors) != 1:
        raise ValueError(f"mosaic tiles span multiple sectors: {sorted(sectors)}")
    for tile in tiles[1:]:
        if len(tile["time"]) != len(reference_time) or not np.allclose(tile["time"], reference_time, rtol=0.0, atol=1e-8):
            raise ValueError(f"mosaic tile time bins do not match: {tile['path']}")
    min_x = min(tile["x0"] for tile in tiles)
    min_y = min(tile["y0"] for tile in tiles)
    max_x = max(tile["x0"] + tile["flux"].shape[2] for tile in tiles)
    max_y = max(tile["y0"] + tile["flux"].shape[1] for tile in tiles)
    width = int(max_x - min_x)
    height = int(max_y - min_y)
    mosaic = np.full((len(reference_time), height, width), np.nan, dtype="f4")
    presence = np.zeros((height, width), dtype=np.int16)
    for tile in tiles:
        flux = tile["flux"]
        y0 = int(tile["y0"] - min_y)
        x0 = int(tile["x0"] - min_x)
        y1 = y0 + flux.shape[1]
        x1 = x0 + flux.shape[2]
        target = mosaic[:, y0:y1, x0:x1]
        both_finite = np.isfinite(target) & np.isfinite(flux)
        if np.count_nonzero(both_finite) and not np.allclose(target[both_finite], flux[both_finite], rtol=0.0, atol=0.0):
            raise ValueError(f"overlapping mosaic tile pixels differ: {tile['path']}")
        fill = ~np.isfinite(target) & np.isfinite(flux)
        target[fill] = flux[fill]
        presence[y0:y1, x0:x1] += 1
    wcs, reference_tile_index = mosaic_wcs_from_tiles(tiles, min_x, min_y, width, height)
    return {
        "flux": mosaic,
        "time": np.asarray(reference_time, dtype=float),
        "wcs": wcs,
        "presence": presence,
        "shape": [height, width],
        "raw_origin": [int(min_x), int(min_y)],
        "sector": int(tiles[0]["sector"]),
        "reference_tile_index": int(reference_tile_index),
        "wcs_consistency": wcs_consistency_metrics(tiles, wcs, min_x, min_y),
    }


def write_binned_mosaic_fits(mosaic, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flux = np.ascontiguousarray(mosaic["flux"], dtype="f4")
    time = np.asarray(mosaic["time"], dtype=float)
    ny, nx = flux.shape[1:]
    primary = fits.PrimaryHDU()
    primary.header["SECTOR"] = int(mosaic["sector"])
    primary.header["PREBIN"] = True
    primary.header["MOSAIC"] = True
    primary.header["RAWX0"] = int(mosaic["raw_origin"][0])
    primary.header["RAWY0"] = int(mosaic["raw_origin"][1])
    primary.header["TILECT"] = int(mosaic.get("tile_count", 0))
    columns = fits.ColDefs([
        fits.Column(name="TIME", format="D", array=time),
        fits.Column(name="TIMECORR", format="E", array=np.zeros(len(time), dtype="f4")),
        fits.Column(name="QUALITY", format="J", array=np.zeros(len(time), dtype=np.int32)),
        fits.Column(name="FLUX", format=f"{nx * ny}E", dim=f"({nx},{ny})", array=flux),
    ])
    pixels = fits.BinTableHDU.from_columns(columns, name="PIXELS")
    aperture_header = mosaic["wcs"].to_header()
    aperture = fits.ImageHDU(np.asarray(mosaic["presence"], dtype=np.int16), header=aperture_header, name="APERTURE")
    fits.HDUList([primary, pixels, aperture]).writeto(path, overwrite=True, checksum=True)
    return path


def assemble_binned_mosaic(tile_paths, out_fits, sidecar_path, bin_hours=3.0):
    tiles = [load_binned_tile(path, bin_hours=bin_hours) for path in tile_paths]
    mosaic = stitch_binned_tiles(tiles)
    mosaic["tile_count"] = len(tiles)
    write_binned_mosaic_fits(mosaic, out_fits)
    payload = {
        "schema": "astro-moving-followup-binned-mosaic-v1",
        "mosaic_fits_path": str(Path(out_fits)),
        "mosaic_fits_sha256": sha256_file(out_fits),
        "shape": mosaic["shape"],
        "raw_origin": mosaic["raw_origin"],
        "sector": mosaic["sector"],
        "time_bins": int(len(mosaic["time"])),
        "time_first_last_btjd": [float(mosaic["time"][0]), float(mosaic["time"][-1])],
        "bin_hours": float(bin_hours),
        "reference_tile_index": int(mosaic["reference_tile_index"]),
        "wcs_consistency": mosaic["wcs_consistency"],
        "tiles": [
            {
                "path": str(tile["path"]),
                "sha256": tile["sha256"],
                "raw_origin": [tile["x0"], tile["y0"]],
                "shape": [int(x) for x in tile["flux"].shape[1:]],
                "input_meta": tile["meta"],
            }
            for tile in tiles
        ],
        "limitations": [
            "the mosaic WCS is a single tangent-plane approximation shifted from the central tile; per-tile consistency residuals are recorded rather than zero",
            "tiles must be integer-aligned subsets of the same FFI pixel grid with matching binned time axes",
        ],
    }
    compact_write(payload, sidecar_path)
    return payload


def mosaic_execution_manifest_variant(manifest_path):
    path = Path(manifest_path)
    name = path.name
    prefix = "moving-followup-mosaic-execution"
    suffix = "-manifest.json"
    parent = path.parent.name
    parent_variant = ""
    if parent and parent != "." and parent != prefix:
        parent_variant = "-" + parent.removeprefix(prefix + "-").replace("_", "-")
    if name == prefix + suffix:
        return parent_variant
    name_variant = ""
    if name.startswith(prefix + "-") and name.endswith(suffix):
        name_variant = name[len(prefix):-len(suffix)]
    else:
        name_variant = "-" + path.stem.replace("_", "-")
    return name_variant + parent_variant


def validate_mosaic_plan_lineage(plan_path, source_manifest_path):
    source_manifest = json.loads(Path(source_manifest_path).read_text())
    expected = source_manifest.get("plan_sha256")
    if not expected:
        raise ValueError(f"source execution manifest does not record its input plan hash: {source_manifest_path}")
    actual = sha256_file(plan_path)
    if actual != expected:
        raise ValueError("supplied moving-followup plan does not match the plan that produced the source acquisitions")
    return actual


def validate_mosaic_scan_lineage(scan_row, mosaic_info, metrics_path, source_manifest_path=None, mosaic_manifest=None):
    metrics_path = Path(metrics_path)
    actual_metrics_hash = sha256_file(metrics_path)
    if actual_metrics_hash != scan_row.get("scan_metrics_sha256"):
        raise ValueError(f"mosaic scan metrics hash does not match manifest row: {metrics_path}")
    sidecar_path = Path(mosaic_info["mosaic_sidecar_path"])
    sidecar = json.loads(sidecar_path.read_text())
    mosaic_fits_path = sidecar_path.parent / "mosaic-binned.fits"
    mosaic_hash = sha256_file(mosaic_fits_path)
    if mosaic_hash != sidecar.get("mosaic_fits_sha256"):
        raise ValueError(f"mosaic FITS hash does not match its sidecar: {mosaic_fits_path}")
    if mosaic_hash != scan_row.get("fits_sha256"):
        raise ValueError(f"mosaic scan is not bound to the current mosaic FITS bytes: {metrics_path}")
    scan_metrics = json.loads(metrics_path.read_text())
    if scan_metrics.get("fits_sha256") != mosaic_hash:
        raise ValueError(f"mosaic scan metrics lack the current mosaic FITS hash: {metrics_path}")
    if mosaic_manifest is not None and source_manifest_path is not None:
        expected = mosaic_manifest.get("source_execution_manifest_sha256")
        actual = sha256_file(source_manifest_path)
        if expected != actual:
            raise ValueError("mosaic execution manifest does not match the supplied source execution manifest")
        source_manifest = json.loads(Path(source_manifest_path).read_text())
        epoch_label = scan_row.get("epoch_label")
        acquisitions = sorted(
            (row for row in source_manifest.get("acquisitions", []) if row.get("epoch_label") == epoch_label),
            key=lambda row: int(row.get("window_index", 0)),
        )
        expected_tile_hashes = [row.get("fits_sha256") for row in acquisitions]
        actual_tile_hashes = [row.get("sha256") for row in sidecar.get("tiles", [])]
        if actual_tile_hashes != expected_tile_hashes:
            raise ValueError(f"mosaic sidecar tile hashes do not match source acquisitions for {epoch_label}")
    return sidecar
