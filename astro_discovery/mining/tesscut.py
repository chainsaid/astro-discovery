"""TESScut acquisition adapter used by mining pilots."""
from __future__ import annotations

import shutil
import tempfile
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
    with tempfile.TemporaryDirectory(prefix=".tesscut-", dir=out.parent) as tmp:
        staged = Path(tmp) / "cutout.fits"
        if fits_rows:
            source = fits_rows[0]
            if source.resolve() == out.resolve():
                return out
            shutil.copyfile(source, staged)
        else:
            zip_rows = [row for row in rows if row.suffix.lower() == ".zip"]
            if not zip_rows:
                raise ValueError(f"Tesscut download produced no FITS or zip artifact: {rows}")
            root = Path(tmp).resolve()
            with zipfile.ZipFile(zip_rows[0]) as archive:
                members = archive.infolist()
                for member in members:
                    if not (root / member.filename).resolve().is_relative_to(root):
                        raise ValueError(f"unsafe path in Tesscut zip: {member.filename}")
                cutouts = sorted(
                    (member for member in members
                     if not member.is_dir() and Path(member.filename).suffix.lower() == ".fits"),
                    key=lambda member: member.filename,
                )
                if not cutouts:
                    raise ValueError(f"Tesscut zip contained no FITS files: {zip_rows[0]}")
                with archive.open(cutouts[0]) as src, staged.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        staged.replace(out)
    return out


def normalize_tesscut_size(size):
    if isinstance(size, (int, float)):
        return int(size)
    if len(size) != 2:
        raise ValueError("rectangular TESScut size must be (height, width)")
    return (int(size[0]), int(size[1]))


def tesscut_available_sectors(ra_deg: float, dec_deg: float) -> list[int]:
    try:
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        from astroquery.mast import Tesscut
    except ImportError as exc:
        raise RuntimeError("TESScut acquisition requires astropy and astroquery") from exc
    coordinates = SkyCoord(float(ra_deg), float(dec_deg), unit=u.deg, frame="icrs")
    sectors = Tesscut.get_sectors(coordinates=coordinates)
    return sorted({int(row) for row in sectors["sector"]})


def acquire_tess_cutout(ra_deg: float, dec_deg: float, size, sector: int, out: str | Path,
                        available_sectors: list[int] | None = None) -> Path:
    try:
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        from astroquery.mast import Tesscut
    except ImportError as exc:
        raise RuntimeError("TESScut acquisition requires astropy and astroquery") from exc
    coordinates = SkyCoord(float(ra_deg), float(dec_deg), unit=u.deg, frame="icrs")
    available = sorted({int(row) for row in (available_sectors if available_sectors is not None else tesscut_available_sectors(ra_deg, dec_deg))})
    if int(sector) not in available:
        raise ValueError(f"TESScut does not report sector {sector} for ({ra_deg}, {dec_deg}); available={available}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    import time as _time
    import fcntl as _fcntl
    # MAST rate-limits parallel cutout campaigns (HTTP 429 at ~6 concurrent
    # downloads): a machine-wide three-slot semaphore bounds concurrency while
    # keeping throughput. Retries with backoff are the second layer.
    # user-private lock dir: a predictable shared-/tmp path lets any local account
    # reserve the slots and block every download on this machine
    lock_dir = Path.home() / ".cache" / "tesscut-download-slots"
    lock_dir.mkdir(parents=True, exist_ok=True)
    try:
        lock_dir.chmod(0o700)
    except OSError:
        pass
    slot_paths = [lock_dir / f"slot-{i}.lock" for i in range(3)]
    last_exc = None
    for attempt in range(4):
        lock = None
        for slot_path in slot_paths:
            handle = open(slot_path, "w")
            try:
                _fcntl.flock(handle, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                lock = handle
                break
            except OSError:
                handle.close()
        if lock is None:
            lock = open(slot_paths[0], "w")
            _fcntl.flock(lock, _fcntl.LOCK_EX)
        try:
            with tempfile.TemporaryDirectory(prefix=".tesscut-download-", dir=out.parent) as download_dir:
                download = Tesscut.download_cutouts(
                    coordinates=coordinates,
                    size=normalize_tesscut_size(size),
                    sector=int(sector),
                    path=download_dir,
                )
                result = materialize_tesscut_download(download, out)
            _time.sleep(2)
            return result
        except Exception as exc:  # downloads are flaky under load; retry before failing the window
            last_exc = exc
            if attempt < 3:
                _time.sleep(20 * (attempt + 1))
        finally:
            try:
                _fcntl.flock(lock, _fcntl.LOCK_UN)
            except OSError:
                pass
            lock.close()
    raise last_exc

