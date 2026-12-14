"""The sessions of the shams of the pilot, which the dataset builder discards (pre-registration of the pilot with a drawn target, 13.4).

The degrader exits with 3 on purpose on the sham (injection.real_node_degradation), and anomaly_range_seconds of
build_dataset.py discards every rc other than 0 as a «sham control» before write_session: the 3 shams of the
pilot never enter the dataset, and without a session no model scores them, so the «attributed sham catch» of
section 6 cannot be computed. Here they are written with the SAME functions of the builder, imported and never
modified (load_clean, run_target, no_callbacks, anomaly_range_seconds, split_pre_injection, write_session,
copy_sidecar, under_supported_columns, _write_meta, istante_accensione), and with the same arguments as the
datasets of the campaign (--con-supporto-minimo --min-supporto-colonna 45
--min-pre-windows 1, derived features on, stitches off, our nodes removed).

What it writes, for every sham run (anomaly_log with a sham degradation and rc 3) of the blocks passed:
- sessions/<block>__<run>__test and, with enough clean windows, __pre and P0/<key>/meta.json;
- P1/<key>/meta.json if the baseline of the block is in the dataset (if it is missing it is written, as the
  build does);
- a row in manifest["run"] with sham: true, start_seconds and end_seconds (from the info of
  anomaly_range_seconds, which carries them also on the discarded run), first_window_id, n_pre_windows,
  test_session; the key in its boot of folds.json. event_metrics.segments skips them anyway.
No P2: the shams serve only the attributed sham catch of the pilot.

It refuses to write into the archive of the raw data and into the datasets of the campaign; on a manifest that
exists it needs --merge and leaves a copy of it alongside (manifest.json.before_shams_<date>, never overwritten).

Usage:
  python -m ros2_anomaly.orchestration.launch.pilot_sham_sessions --block <block folder> [--block ...] --out <dataset>
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

from ros2_anomaly.config import CAMPAIGN_DATASETS_DIR, CAMPAIGN_DIR, RAW_ARCHIVE_DIR, SCREENING_DATASETS_DIR

# The builder: the module of the package (ros2_anomaly/data/build_dataset.py), whose file load_build checks.
BUILD = Path(__file__).resolve().parents[2] / "data" / "build_dataset.py"
ARCHIVE = RAW_ARCHIVE_DIR
# the datasets of the campaign are not touched: the shams go into the dataset of the pilot, apart
FORBIDDEN_DATASETS = (CAMPAIGN_DATASETS_DIR,
                      SCREENING_DATASETS_DIR,
                      CAMPAIGN_DIR / "datasets_pro_trial_20261022")
# the arguments of the datasets of the campaign
MIN_PRE_WINDOWS = 1
MIN_COLUMN_SUPPORT = 45


def load_build(path=BUILD):
    """The builder module, imported from the package and checked against its file: no copy, no change."""
    from ros2_anomaly.data import build_dataset as B  # noqa: PLC0415
    if Path(B.__file__).resolve() != path.resolve():
        raise SystemExit(f"imported {B.__file__}, expected {path}")
    return B


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def inside(p, root):
    try:
        Path(p).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def is_sham(run_dir):
    """(true, anomaly_log) if the run is a sham: a sham degradation and rc 3, as the degrader exits."""
    al = run_dir / "anomaly_log.json"
    if not al.is_file():
        return False, None
    a = json.loads(al.read_text())["anomalies"][0]
    deg = a.get("degradation") if isinstance(a.get("degradation"), dict) else {}
    return bool(deg.get("sham")) and a.get("return_code") == 3, a


def machine_of(block):
    """The machine is the folder under the archive (<machine>/blocks/<block>), as in the build."""
    parts = block.resolve().parts
    if ARCHIVE.resolve().parts == parts[:len(ARCHIVE.resolve().parts)]:
        rest = parts[len(ARCHIVE.resolve().parts):]
        if rest and rest[0] != "_staging":
            return rest[0]
    return None


def write_shams(blocks, out, B, merge=False, machine=None, min_pre=MIN_PRE_WINDOWS,
                threshold=MIN_COLUMN_SUPPORT):
    out = Path(out)
    if inside(out, ARCHIVE) or any(inside(out, d) for d in FORBIDDEN_DATASETS):
        raise SystemExit(f"{out}: inside the archive of the raw data or inside the datasets of the campaign, "
                         f"nothing is written")
    fm = out / "manifest.json"
    if fm.exists() and not merge:
        raise SystemExit(f"{fm} exists: adding the shams to that dataset needs --merge")
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    man = json.loads(fm.read_text()) if fm.exists() else {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": str(ARCHIVE), "runs": {}, "sessions": {},
        "discarded": {}, "note": "dataset written only by pilot_sham_sessions.py"}
    ff = out / "folds.json"
    folds = json.loads(ff.read_text()) if ff.exists() else {}
    if fm.exists():
        copy = out / f"manifest.json.before_shams_{time.strftime('%Y%m%d_%H%M%S')}"
        if copy.exists():
            raise SystemExit(f"{copy} already exists: a copy is never overwritten")
        shutil.copy2(fm, copy)
        if ff.exists():
            shutil.copy2(ff, out / f"folds.json.before_shams_{time.strftime('%Y%m%d_%H%M%S')}")
    sessions = out / "sessions"
    written, skipped = [], {}
    for block in map(Path, blocks):
        env = machine or machine_of(block) or "unknown"
        for run_dir in sorted(p for p in block.iterdir() if p.is_dir()):
            if run_dir.name.startswith("00_") or run_dir.name in B.NOT_RUN_FOLDERS:
                continue
            sham, a = is_sham(run_dir)
            if not sham:
                continue
            key = f"{block.name}__{run_dir.name}"
            # the reasons for skipping go into the manifest (skipped_pilot_shams) as they are
            if key in man["runs"]:
                skipped[key] = "already in the manifest"
                continue
            csvs = sorted(run_dir.glob("traces/*/aggregated_000.csv"))
            if not csvs:
                skipped[key] = "no aggregated_000.csv"
                continue
            st = {}
            # the same steps as the branch of the blocks of the build (build_dataset.py, section 2)
            df = B.load_clean(csvs, key, derived=True, stitches=False, stats=st, own_nodes=True,
                              target=B.run_target(run_dir))
            if df.empty:
                skipped[key] = "empty csv after the cleaning"
                continue
            if B.no_callbacks(df):
                skipped[key] = "cb_count e pub_count interamente a zero"
                continue
            rng, info = B.anomaly_range_seconds(run_dir, df)
            # on the sham rng is None by construction (rc 3, «sham control»); the times are in the info
            if "start_seconds" not in info or info["end_seconds"] <= 0:
                skipped[key] = info.get("reason", "times of the sham fault missing")
                continue
            rng = f"{max(info['start_seconds'], 0.0):.0f}-{info['end_seconds']:.0f}"
            test_name = f"{key}__test"
            t_info = B.write_session(df, sessions / test_name)
            sc = B.copy_sidecar(sorted({c.parent for c in csvs} | {run_dir}), sessions / test_name)
            if sc:
                st["sidecar"] = sc
            man["sessions"][test_name] = {**t_info, **st, "origin": str(run_dir), "machine": env}
            pre, _ = B.split_pre_injection(df, int(a["start_ns"]))
            n_pre = pre["window_id"].nunique() if not pre.empty else 0
            entry = {**{k: v for k, v in info.items() if k != "reason"}, "test_session": test_name,
                     "protocols": [], "machine": env, "build_discard_reason": info.get("reason")}
            if n_pre >= min_pre:
                pre_name = f"{key}__pre"
                p_info = B.write_session(pre, sessions / pre_name)
                man["sessions"][pre_name] = {**p_info, "origin": str(run_dir), "machine": env}
                B._write_meta(out / "P0" / key, pre_name, test_name, rng, B.under_supported_columns(pre, threshold),
                              threshold)
                entry["protocols"].append("P0")
            else:
                entry["p0_skipped"] = f"only {n_pre} clean windows before the injection"
            # P1: the baseline of the block, the one of the dataset if it is there, otherwise written here as in the build
            base_name = f"{block.name}__baseline"
            sess_base = sessions / base_name / "aggregated_000.csv"
            if base_name in man["sessions"] and sess_base.exists():
                import pandas as pd  # noqa: PLC0415
                df_base = pd.read_csv(sess_base)
            else:
                base_csvs = sorted((block / "00_baseline").glob("traces/*/aggregated_000.csv"))
                df_base = None
                if base_csvs:
                    st_b = {}
                    df_base = B.load_clean(base_csvs, base_name, derived=True, stitches=False, stats=st_b,
                                           own_nodes=True)
                    if B.no_callbacks(df_base):
                        df_base = None
                    else:
                        b_info = B.write_session(df_base, sessions / base_name)
                        sc = B.copy_sidecar(sorted({c.parent for c in base_csvs} | {block / "00_baseline"}),
                                            sessions / base_name)
                        if sc:
                            st_b["sidecar"] = sc
                        man["sessions"][base_name] = {**b_info, **st_b, "origin": str(block / "00_baseline"),
                                                      "machine": env}
            if df_base is not None:
                B._write_meta(out / "P1" / key, base_name, test_name, rng,
                              B.under_supported_columns(df_base, threshold), threshold)
                entry["protocols"].append("P1")
            entry.update(n_pre_windows=int(n_pre), range_seconds=rng, sham=True,
                         p2_skipped="sham sessions of the pilot: P2 not written",
                         written_from="pilot_sham_sessions.py", build_dataset_md5=md5(B.__file__))
            man["runs"][key] = entry
            # the boot: the one of the other runs of the same block in the dataset, or from the provenance as the build
            boot = next((k for k, rs in folds.items() if any(r.split("__")[0] == block.name for r in rs)), None)
            if boot is None:
                t = B.boot_instant(run_dir / "provenance_pre.json")
                boot = f"boot_{int(t)}" if t is not None else f"__NO_PROVENANCE_{block.name}"
            folds.setdefault(boot, []).append(key)
            written.append(dict(run=key, boot=boot, windows=t_info["windows"], nodes=t_info["nodes"],
                                start_seconds=info["start_seconds"], end_seconds=info["end_seconds"],
                                first_window_id=info["first_window_id"], n_pre=int(n_pre),
                                target_name=info.get("target_name"), protocols="+".join(entry["protocols"])))
    man.setdefault("pilot_shams", {})
    man["pilot_shams"].update({s["run"]: dict(written=time.strftime("%Y-%m-%dT%H:%M:%S"),
                                               build_dataset=str(B.__file__), build_dataset_md5=md5(B.__file__))
                                for s in written})
    if skipped:
        man["skipped_pilot_shams"] = {**man.get("skipped_pilot_shams", {}), **skipped}
    fm.write_text(json.dumps(man, indent=1))
    ff.write_text(json.dumps(folds, indent=2))
    return written, skipped


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", dest="blocks", action="append", required=True,
                    help="folder of a block (repeatable)")
    ap.add_argument("--out", required=True, help="folder of the dataset of the pilot")
    ap.add_argument("--merge", dest="merge", action="store_true", help="add to a manifest that already exists")
    ap.add_argument("--machine", dest="machine", help="name of the machine, if the block is not under the archive")
    ap.add_argument("--build", default=str(BUILD))
    a = ap.parse_args(argv)
    B = load_build(Path(a.build))
    written, skipped = write_shams(a.blocks, a.out, B, a.merge, a.machine)
    for s in written:
        print("  ", s)
    for k, v in skipped.items():
        print(f"   skipped {k}: {v}")
    print(f"{len(written)} shams written in {a.out} (build_dataset {md5(B.__file__)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
