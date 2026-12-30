#!/usr/bin/env python3
"""
11_cmip_sea_ice_extent.py — Northern Hemisphere sea ice extent for each CMIP model, from the files in S3.

Reads monthly sea ice concentration and ocean cell area, one model at a time, and writes one small
file per model: extent by member, year and month (million km²). Extent is the summed area of cells
north of the equator with at least 15% ice. Stands alone (no imports from this repo) so it can run
in a Kubernetes job. Needs numpy, xarray, netCDF4, s3fs and S3 credentials in the environment.

  python scripts/11_cmip_sea_ice_extent.py --era cmip6 --dry-run        # list models, members, files
  python scripts/11_cmip_sea_ice_extent.py --era cmip6 --jobs 8         # compute and upload
  python scripts/11_cmip_sea_ice_extent.py --era cmip6 --check-only     # the checks table
  python scripts/11_cmip_sea_ice_extent.py --era cmip6 --sectors sectors.json   # also by sector

Output: <root>/<era>/derived/sie_<model>_historical.nc and checks_<era>.md
"""
import argparse
import json
import multiprocessing
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cftime
import fsspec
import numpy as np
import xarray as xr

ENDPOINT = "https://s3-west.nrp-nautilus.io"
EXPECTED = {"ACCESS-CM2": 10, "ACCESS-ESM1-5": 40, "CanESM5": 25,          # CMIP6, Hoffman et al. (2025) Table S1
            "IPSL-CM6A-LR": 33, "MIROC6": 50, "MRI-ESM2-0": 10}
LAT_NAMES = ("latitude", "lat", "nav_lat", "TLAT")
LON_NAMES = ("longitude", "lon", "nav_lon", "TLONG")
MEMBER = re.compile(r"r\d+i\d+p\d+f\d+")
CHUNK = 120                                                              # months read at a time


def storage(root, endpoint):
    """File system for the data root (S3 or a local folder)."""
    if root.startswith("s3://"):
        return fsspec.filesystem("s3", client_kwargs={"endpoint_url": endpoint},
                                 config_kwargs={"s3": {"addressing_style": "path"}})
    return fsspec.filesystem("file")


def strip(root):
    return root[5:] if root.startswith("s3://") else root


def list_nc(fs, folder):
    return sorted(p for p in fs.ls(folder, detail=False) if p.endswith(".nc")) if fs.exists(folder) else []


def fetch(fs, remote, scratch):
    """Copy one file to scratch and return its local path."""
    local = Path(scratch) / Path(remote).name
    fs.get(remote, str(local))
    return local


def member_key(m):
    return tuple(int(x) for x in re.findall(r"\d+", m))


def grid_2d(ds, names, shape, dims):
    """Latitude or longitude as a 2D array on the concentration grid."""
    for n in names:
        if n in ds.variables:
            v = ds[n]
            if v.ndim == 2 and v.shape == shape:
                return v.values.astype(float)
            if v.ndim == 1 and v.dims[0] in dims:
                return np.broadcast_to(v.values.reshape([-1 if d == v.dims[0] else 1 for d in dims]), shape).astype(float)
    raise ValueError(f"no usable {names[0]} in file")


def sector_masks(lat, lon, sectors):
    """One yes/no mask per sector from latitude and longitude limits (longitude −180 to 180)."""
    lon = (lon + 180) % 360 - 180
    out = {}
    for name, b in sectors.items():
        in_lon = (lon >= b["lon_min"]) & (lon <= b["lon_max"]) if b["lon_min"] <= b["lon_max"] \
            else (lon >= b["lon_min"]) | (lon <= b["lon_max"])          # box that crosses the date line
        out[name] = in_lon & (lat >= b["lat_min"]) & (lat <= b["lat_max"])
    return out


def extent_one_file(path, area, sectors):
    """Extent for every month of one file: (years, months, total, by sector), million km²."""
    with xr.open_dataset(path, decode_times=False) as ds:
        da = ds["siconc"]
        da = da.squeeze([d for d in da.dims if d != "time" and da.sizes[d] == 1], drop=True).transpose("time", ...)
        shape, dims = da.shape[1:], da.dims[1:]
        if area.shape != shape:
            raise ValueError(f"cell area grid {area.shape} differs from concentration grid {shape}")
        lat = grid_2d(ds, LAT_NAMES, shape, dims)
        north = lat > 0
        masks = sector_masks(lat, grid_2d(ds, LON_NAMES, shape, dims), sectors) if sectors else {}
        t = ds["time"]
        dates = cftime.num2date(t.values, t.attrs["units"], t.attrs.get("calendar", "standard"))
        years, months = np.array([d.year for d in dates]), np.array([d.month for d in dates])
        w = np.where(np.isfinite(area), area, 0.0) / 1e12
        total, by_sector, scale = np.full(len(dates), np.nan), np.full((len(masks), len(dates)), np.nan), None
        for i in range(0, len(dates), CHUNK):
            sic = da[i:i + CHUNK].values
            if scale is None:                                            # percent (0–100) or fraction (0–1)
                scale = 100.0 if np.nanmax(np.where(sic < 1e3, sic, np.nan)) > 1.5 else 1.0
            ice = (sic >= 0.15 * scale) & (sic <= 1.001 * scale)           # missing and fill values count as no ice
            total[i:i + CHUNK] = (ice & north).reshape(len(sic), -1) @ w.ravel()
            for k, m in enumerate(masks.values()):
                by_sector[k, i:i + CHUNK] = (ice & north & m).reshape(len(sic), -1) @ w.ravel()
    return years, months, total, by_sector


def one_member(job):
    """Download one member's files, compute extent, delete the files."""
    root, endpoint, member, files, area, sectors, scratch = job
    fs = storage(root, endpoint)
    work = Path(scratch) / member
    work.mkdir(parents=True, exist_ok=True)
    try:
        parts = [extent_one_file(fetch(fs, f, work) if root.startswith("s3://") else f, area, sectors) for f in files]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return member, [np.concatenate([p[i] for p in parts], axis=-1) for i in range(4)]


def cell_area(fs, folder, scratch, first_file, root):
    """Ocean cell area (m²) for one model. Falls back to a regular-grid formula when no file was downloaded."""
    files = list_nc(fs, folder)
    if files:
        local = fetch(fs, files[0], scratch) if root.startswith("s3://") else files[0]
        with xr.open_dataset(local) as ds:
            name = "areacello" if "areacello" in ds else "areacella"
            return ds[name].squeeze().values.astype(float), f"{name} file"
    local = fetch(fs, first_file, scratch) if root.startswith("s3://") else first_file
    with xr.open_dataset(local, decode_times=False) as ds:
        lat, lon = (next((ds[n] for n in names if n in ds.variables), None) for names in (LAT_NAMES, LON_NAMES))
        if lat is None or lon is None or lat.ndim != 1 or lon.ndim != 1:
            raise ValueError("no cell area file, and the grid is not a regular latitude and longitude grid")
        R, la, lo = 6.371e6, np.deg2rad(lat.values), np.deg2rad(lon.values)
        edges = np.concatenate([[max(la[0] - (la[1] - la[0]) / 2, -np.pi / 2)], (la[:-1] + la[1:]) / 2,
                                [min(la[-1] + (la[-1] - la[-2]) / 2, np.pi / 2)]])
        band = R ** 2 * np.abs(np.diff(np.sin(edges))) * abs(lo[1] - lo[0])
        area = np.repeat(band[:, None], lo.size, axis=1)
        return (area if ds["siconc"].dims[-2] == lat.dims[0] else area.T), "computed from a regular grid"


def members_of(files):
    out = {}
    for f in files:
        m = MEMBER.search(Path(f).name)
        if m:
            out.setdefault(m.group(), []).append(f)
    return dict(sorted(out.items(), key=lambda kv: member_key(kv[0])))


def process_model(a, fs, model, sectors):
    """Extent for every member of one model; writes and uploads one file."""
    base = f"{strip(a.root)}/{a.era}"
    members = members_of(list_nc(fs, f"{base}/mon/siconc/{model}"))
    scratch = Path(a.scratch) / model
    scratch.mkdir(parents=True, exist_ok=True)
    area, area_source = cell_area(fs, f"{base}/fx/areacello/{model}", scratch, next(iter(members.values()))[0], a.root)
    jobs = [(a.root, a.endpoint, m, f, area, sectors, str(scratch)) for m, f in members.items()]
    with ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:   # fresh S3 connection per worker
        results = dict(pool.map(one_member, jobs))
    all_years = np.unique(np.concatenate([r[0] for r in results.values()]))
    sie = np.full((len(results), all_years.size, 12), np.nan, np.float32)
    sec = np.full((len(sectors or {}), len(results), all_years.size, 12), np.nan, np.float32)
    for i, (yrs, mons, total, by_sector) in enumerate(results.values()):
        sie[i, np.searchsorted(all_years, yrs), mons - 1] = total
        sec[:, i, np.searchsorted(all_years, yrs), mons - 1] = by_sector
    ds = xr.Dataset({"sie": (("member", "year", "month"), sie, {"units": "million km2", "long_name": "Northern Hemisphere sea ice extent"})},
                    coords={"member": list(results), "year": all_years, "month": np.arange(1, 13)},
                    attrs={"model": model, "era": a.era, "experiment": "historical", "cell_area": area_source,
                           "definition": "summed area of cells north of the equator with concentration of at least 15%"})
    if sectors:
        ds["sie_sector"] = (("sector", "member", "year", "month"), sec, {"units": "million km2"})
        ds = ds.assign_coords(sector=list(sectors))
    out = Path(a.out) / f"sie_{model}_historical.nc"
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out)
    if not a.no_upload:
        fs.put(str(out), f"{base}/derived/{out.name}")
    shutil.rmtree(scratch, ignore_errors=True)
    return ds


def check_row(ds):
    """One line of the checks table for one model."""
    model, sie = ds.attrs["model"], ds["sie"]
    sep = sie.sel(month=9, year=slice(1979, 2014)).mean("year")
    n, want = sie.sizes["member"], EXPECTED.get(ds.attrs["model"])
    gaps = int(sie.isnull().sum())
    notes = []
    if want and n != want:
        notes.append("member count differs")
    if not 4 <= float(sep.mean()) <= 9:
        notes.append("September mean outside 4 to 9")
    if gaps:
        notes.append(f"{gaps} missing months")
    sector = "not run"
    if "sie_sector" in ds:
        ratio = float((ds["sie_sector"].sum("sector").sel(month=9) / sie.sel(month=9)).mean())
        sector = f"{ratio:.3f}"
        if abs(ratio - 1) > 0.05:
            notes.append("sectors do not add up")
    return (f"| {model} | {n} | {want or 'not set'} | {int(sie.year[0])} to {int(sie.year[-1])} | {float(sep.mean()):.2f} | "
            f"{float(sep.min()):.2f} to {float(sep.max()):.2f} | {sector} | {ds.attrs.get('cell_area', '')} | {'; '.join(notes) or 'ok'} |")


def write_checks(a, fs, rows, failed):
    text = (f"# Checks, sea ice extent, {a.era}\n\nSeptember mean is over 1979 to 2014, in million km². Observed is about 6.\n\n"
            "| model | members | expected | years | September mean | range across members | sectors / whole Arctic | cell area | check |\n"
            "|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
    if failed:
        text += "\nFailed:\n" + "".join(f"- {m}: {e}\n" for m, e in failed.items())
    print("\n" + text)
    out = Path(a.out) / f"checks_{a.era}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    if not a.no_upload:
        fs.put(str(out), f"{strip(a.root)}/{a.era}/derived/{out.name}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--era", required=True, choices=["cmip6", "cmip7"])
    p.add_argument("--root", default="s3://arcticwatch", help="S3 bucket or a local folder with the same layout")
    p.add_argument("--endpoint", default=ENDPOINT)
    p.add_argument("--models", nargs="+", default=None, help="default: every model in the bucket")
    p.add_argument("--sectors", default=None, help="JSON file: {name: {lat_min, lat_max, lon_min, lon_max}}")
    p.add_argument("--jobs", type=int, default=4, help="members handled at once")
    p.add_argument("--scratch", default="cmip_scratch")
    p.add_argument("--out", default="cmip_derived")
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()

    fs = storage(a.root, a.endpoint)
    base = f"{strip(a.root)}/{a.era}"
    models = a.models or sorted(Path(m).name for m in fs.ls(f"{base}/mon/siconc", detail=False))
    sectors = json.loads(Path(a.sectors).read_text()) if a.sectors else None

    if a.dry_run:
        for m in models:
            mem = members_of(list_nc(fs, f"{base}/mon/siconc/{m}"))
            n_area = len(list_nc(fs, f"{base}/fx/areacello/{m}"))
            print(f"{m:18s} members {len(mem):3d} (expected {EXPECTED.get(m, 'not set')})  files {sum(map(len, mem.values())):4d}  "
                  f"cell area files {n_area}  first {next(iter(mem), 'none')}  last {next(reversed(mem), 'none')}")
        return

    rows, failed = [], {}
    for m in models:
        try:
            if a.check_only:
                local = Path(a.out) / f"sie_{m}_historical.nc"
                local.parent.mkdir(parents=True, exist_ok=True)
                if a.root.startswith("s3://"):
                    fs.get(f"{base}/derived/{local.name}", str(local))
                ds = xr.open_dataset(local)
            else:
                print(f"\n=== {m}", flush=True)
                ds = process_model(a, fs, m, sectors)
            rows.append(check_row(ds))
            print(rows[-1], flush=True)
        except Exception as e:                                           # one model failing does not stop the rest
            failed[m] = f"{type(e).__name__}: {e}"
            print(f"FAILED {m}: {failed[m]}", flush=True)
    write_checks(a, fs, rows, failed)


if __name__ == "__main__":
    main()
