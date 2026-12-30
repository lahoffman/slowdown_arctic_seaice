#!/usr/bin/env python3
"""
Copy monthly sea ice concentration and ocean cell area from ESGF to our S3 bucket.

Covers the historical experiment of CMIP6 (six models from Hoffman et al. 2025, Table S1)
and of CMIP7 (every model that has published it). Several models are handled at once.
Each model is downloaded to its own scratch folder, copied to S3, then deleted locally.

Needs: pip install "intake-esgf>=2026.9.28", the aws command line tool, and S3 credentials.
NOT YET RUN. Start with --dry-run and check the printed tables.

  python scripts/00_cmip_siconc_to_s3.py --dry-run
  python scripts/00_cmip_siconc_to_s3.py --jobs 4

Safe to rerun: members whose files are already whole in S3 are skipped, and each model ends with a
line saying how many members are complete and which are missing.
"""
import argparse
import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import intake_esgf
from intake_esgf import ESGFCatalog

ENDPOINT = "https://s3-west.nrp-nautilus.io"
BUCKET = "s3://arcticwatch"
NEW_CATALOGUE = ["discovery.east.esgf.io", "discovery.west.esgf.io"]

# model: number of historical members used in Hoffman et al. (2025), Table S1
CMIP6_MODELS = {"ACCESS-CM2": 10, "ACCESS-ESM1-5": 40, "CanESM5": 25,
                "IPSL-CM6A-LR": 33, "MIROC6": 50, "MRI-ESM2-0": 10}

# search terms that differ between the two archives
ICE = {"cmip6": dict(project="CMIP6", table_id="SImon"), "cmip7": dict(project="CMIP7", frequency="mon")}
AREA = {"cmip6": dict(project="CMIP6", table_id="Ofx"), "cmip7": dict(project="CMIP7", frequency="fx")}


def member_column(df):
    """Name of the column that holds the member label (differs between index types)."""
    return "member_id" if "member_id" in df.columns else "variant_label"


def first_members(members, n):
    """First n members by realization number, within the lowest i/p/f combination that has n of them."""
    parsed = {}
    for m in set(members):
        r, i, p, f = map(int, re.match(r"r(\d+)i(\d+)p(\d+)f(\d+)", m).groups())
        parsed.setdefault((i, p, f), []).append((r, m))
    for combo in sorted(parsed):
        if len(parsed[combo]) >= n:
            return [m for _, m in sorted(parsed[combo])[:n]]
    best = max(parsed.values(), key=len)          # fewer than n anywhere: take the largest group
    return [m for _, m in sorted(best)]


def upload_one(path, dest):
    subprocess.run(["aws", "s3", "cp", str(path), f"{dest}/{Path(path).name}",
                    "--endpoint-url", ENDPOINT, "--only-show-errors"], check=True)


def upload(paths, dest):
    """Copy local files to an S3 folder, eight at a time."""
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda p: upload_one(p, dest), paths))


def all_paths(path_dict):
    return [p for v in path_dict.values() for p in (v if isinstance(v, list) else [v])]


def s3_names(dest):
    """File names already in an S3 folder."""
    r = subprocess.run(["aws", "s3", "ls", dest + "/", "--endpoint-url", ENDPOINT], capture_output=True, text=True)
    return [line.split()[-1] for line in r.stdout.splitlines() if line.strip().endswith(".nc")]


def complete(names, member, era):
    """True when one member's files run from January 1850 without a gap (and to December 2014 for CMIP6)."""
    mine = [n for n in names if re.search(rf"(?<![0-9]){member}(?![0-9])", n)]
    spans = sorted(tuple(map(int, re.search(r"(\d{6})-(\d{6})\.nc$", n).groups())) for n in mine
                   if re.search(r"(\d{6})-(\d{6})\.nc$", n))
    if not spans or len(spans) != len(mine) or spans[0][0] != 185001:
        return False
    for (_, end), (start, _) in zip(spans, spans[1:]):
        if start != (end + 1 if end % 100 < 12 else end + 89):          # the month after `end`
            return False
    return era != "cmip6" or spans[-1][1] >= 201412


def fetch(era, model, n_members, scratch, dry_run):
    """Sea ice concentration (chosen members) and cell area for one model."""
    scratch = Path(scratch) / era / model
    intake_esgf.conf.set(local_cache=str(scratch), confirm_download=False)
    # the new catalogue is needed for CMIP7 but has faulty member labels for CMIP6
    intake_esgf.conf.set(indices={i: era == "cmip7" for i in NEW_CATALOGUE})

    cat = ESGFCatalog().search(experiment_id="historical", variable_id="siconc", source_id=model, **ICE[era])
    col = member_column(cat.df)
    if n_members:
        keep = first_members(cat.df[col], n_members)
        cat.df = cat.df[cat.df[col].isin(keep)]
    members = sorted(set(cat.df[col]))
    print(f"\n{era} {model}: {len(members)} members\n  {members}", flush=True)
    dest = f"{BUCKET}/{era}/mon/siconc/{model}"
    if not dry_run:                               # one member at a time, skipping members already whole in S3
        have = s3_names(dest)
        for m in members:
            if complete(have, m, era):
                continue
            try:
                one = ESGFCatalog().search(experiment_id="historical", variable_id="siconc", source_id=model,
                                           **{col: m}, **ICE[era])
                one.df = one.df[one.df[col] == m]
                upload(all_paths(one.to_path_dict()), dest)
            except Exception as e:
                print(f"  {model} {m} FAILED: {str(e)[:300]}", flush=True)
            shutil.rmtree(scratch, ignore_errors=True)
            scratch.mkdir(parents=True, exist_ok=True)
        have = s3_names(dest)
        missing = [m for m in members if not complete(have, m, era)]
        print(f"  {model}: {len(members) - len(missing)} of {len(members)} members complete in S3"
              + (f". MISSING {missing}" if missing else ""), flush=True)

    try:                                          # cell area is often filed under another experiment
        area = ESGFCatalog().search(variable_id="areacello", source_id=model, **AREA[era])
        area.df = area.df.iloc[:1]
        print(f"  {model} cell area: {area.df.iloc[0].to_dict()}", flush=True)
        if not dry_run:
            upload(all_paths(area.to_path_dict()), f"{BUCKET}/{era}/fx/areacello/{model}")
    except Exception as e:
        print(f"  cell area NOT FOUND for {model}: {e}", flush=True)
    if not dry_run:
        shutil.rmtree(scratch, ignore_errors=True)
    return f"{era} {model}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--era", nargs="+", default=["cmip6", "cmip7"], choices=["cmip6", "cmip7"])
    p.add_argument("--scratch", default="~/esgf_scratch", help="temporary download folder")
    p.add_argument("--jobs", type=int, default=4, help="number of models handled at once")
    p.add_argument("--dry-run", action="store_true", help="list what would be copied, download nothing")
    a = p.parse_args()
    scratch = str(Path(a.scratch).expanduser())

    todo = []                                     # (era, model, number of members or None for all)
    for era in a.era:
        if era == "cmip6":
            todo += [(era, m, n) for m, n in CMIP6_MODELS.items()]
        else:                                     # every CMIP7 model with historical monthly sea ice concentration
            try:
                cat = ESGFCatalog().search(experiment_id="historical", variable_id="siconc", **ICE[era])
                models = sorted(set(cat.df["source_id"]))
                print(f"cmip7 models found: {models}")
                todo += [(era, m, None) for m in models]
            except Exception as e:
                print(f"FAILED cmip7 model search: {e}")

    jobs = 1 if a.dry_run else a.jobs             # one at a time keeps the dry-run printout readable
    with ProcessPoolExecutor(jobs) as pool:
        running = {pool.submit(fetch, era, m, n, scratch, a.dry_run): f"{era} {m}" for era, m, n in todo}
        for done in as_completed(running):
            try:
                print(f"DONE {done.result()}", flush=True)
            except Exception as e:
                print(f"FAILED {running[done]}: {e}", flush=True)


if __name__ == "__main__":
    main()
