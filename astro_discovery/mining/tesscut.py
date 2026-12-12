"""TESScut acquisition adapter used by mining pilots."""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path


def _download_rows(result):
    if result is None:
        return []
    if isinstance(result, (str, Path)):
        return [Path(result)]
    colnames = getattr(result, "colnames", None)
    if colnames:
        for column in ("Local Path", "local_path", "path"):
            if column in colnames:
                return [Path(str(row)) for row in result[column]]
    try:
        return [Path(row) for row in result]
    except TypeError:
        return [Path(result)]


def materialize_tesscut_download(download_result, out: str | Path) -> Path:
    """Materialize the first FITS cutout from a Tesscut download at ``out``.

    Tesscut versions differ in whether they return extracted FITS paths or zip
    archives.  The mining runner needs one deterministic path, so extraction is
    normalized here rather than in scan configuration.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = _download_rows(download_result)
    fits_rows = [row for row in rows if row.suffix.lower() == ".fits"]
    if fits_rows:
        source = fits_rows[0]
        if source.resolve() != out.resolve():
            shutil.copyfile(source, out)
        return out
    zip_rows = [row for row in rows if row.suffix.lower() == ".zip"]
    if not zip_rows:
        raise ValueError(f"Tesscut download produced no FITS or zip artifact: {rows}")
    extract_dir = out.parent / f"{out.stem}-extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    extract_root = extract_dir.resolve()
    with zipfile.ZipFile(zip_rows[0]) as archive:
        for member in archive.infolist():
            target = (extract_dir / member.filename).resolve()
            if not target.is_relative_to(extract_root):
                raise ValueError(f"unsafe path in Tesscut zip: {member.filename}")
            archive.extract(member, extract_dir)
    extracted = sorted(extract_dir.rglob("*.fits"))
    if not extracted:
        raise ValueError(f"Tesscut zip contained no FITS files: {zip_rows[0]}")
    shutil.copyfile(extracted[0], out)
    return out


def acquire_tess_cutout(ra_deg: float, dec_deg: float, size: int, sector: int, out: str | Path) -> Path:
    try:
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        from astroquery.mast import Tesscut
    except ImportError as exc:
        raise RuntimeError("TESScut acquisition requires astropy and astroquery") from exc
    coordinates = SkyCoord(float(ra_deg), float(dec_deg), unit=u.deg, frame="icrs")
    sectors = Tesscut.get_sectors(coordinates=coordinates)
    available = [int(row) for row in sectors["sector"]]
    if int(sector) not in available:
        raise ValueError(f"TESScut does not report sector {sector} for ({ra_deg}, {dec_deg}); available={available}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    download = Tesscut.download_cutouts(
        coordinates=coordinates,
        size=int(size),
        sector=int(sector),
        path=str(out.parent),
    )
    return materialize_tesscut_download(download, out)
