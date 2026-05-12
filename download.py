#!/usr/bin/env python3
"""Driver for downloading robotics/VLA datasets with sample-first workflow.

Usage:
    download.py list
    download.py status
    download.py sample <name|all>
    download.py inspect <name>
    download.py full   <name|all>   [--yes]
    download.py login                # huggingface-cli login wrapper

State lives in scripts/state.json. Downloads go to:
    <root>/vla_data/_samples/<name>/
    <root>/vla_data/_full/<name>/
HF cache lives under <root>/tmp/hf_cache so we don't fill ~/.cache.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    sys.exit("Missing PyYAML. Install:  sudo pip3 install pyyaml huggingface_hub hf_transfer")

# -------- paths --------
SCRIPT_DIR = Path(__file__).resolve().parent
REGISTRY   = SCRIPT_DIR / "datasets.yaml"
STATE      = SCRIPT_DIR / "state.json"
CUSTOM_DIR = SCRIPT_DIR / "custom"

ROOT       = Path(os.environ.get("PAVLA_ROOT", "/homeL/1sliu/pavla"))
SAMPLE_DIR = ROOT / "vla_data" / "_samples"
FULL_DIR   = ROOT / "vla_data" / "_full"
HF_CACHE   = ROOT / "tmp" / "hf_cache"

SAFETY_MARGIN = 1.2   # require 20% extra free space over approx_gb


# -------- helpers --------
def load_registry() -> dict[str, dict[str, Any]]:
    with open(REGISTRY) as f:
        return yaml.safe_load(f)["datasets"]


def load_state() -> dict[str, Any]:
    if STATE.exists():
        with open(STATE) as f:
            return json.load(f)
    return {}


def save_state(state: dict[str, Any]) -> None:
    STATE.write_text(json.dumps(state, indent=2, sort_keys=True))


def stamp(state: dict, name: str, key: str, **extra) -> None:
    state.setdefault(name, {})[key] = {
        "at": dt.datetime.now().isoformat(timespec="seconds"),
        **extra,
    }
    save_state(state)


def dir_size_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    total = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def human(nbytes: int) -> str:
    x = float(nbytes)
    for unit in ("B", "KB", "MB", "GB", "TB", "PB"):
        if x < 1024 or unit == "PB":
            return f"{x:7.2f} {unit}"
        x /= 1024
    return f"{x:7.2f} PB"


def free_bytes(target: Path) -> int:
    target.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(target).free


def can_write(p: Path) -> bool:
    try:
        p.mkdir(parents=True, exist_ok=True)
        t = p / ".permcheck"
        t.write_text("x")
        t.unlink()
        return True
    except OSError:
        return False


# -------- HF download --------
def hf_snapshot(repo_id: str, repo_type: str, target: Path,
                allow_patterns: list[str] | None) -> None:
    """Use huggingface_hub.snapshot_download with hf_transfer if available."""
    from huggingface_hub import snapshot_download

    target.mkdir(parents=True, exist_ok=True)
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    os.environ.setdefault("HF_HOME", str(HF_CACHE))

    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        local_dir=str(target),
        allow_patterns=allow_patterns,
        max_workers=8,
        # tqdm progress bars are on by default
    )


# -------- subcommands --------
def cmd_list(args, registry, state):
    print(f"{'NAME':40s} {'KIND':14s} {'APPROX':>10s}  {'STATUS':12s}  NOTES")
    print("-" * 110)
    for name, cfg in registry.items():
        approx = f"{cfg.get('approx_gb'):.1f}G" if cfg.get("approx_gb") else "?"
        st = []
        if (SAMPLE_DIR / name).exists():
            st.append("sampled")
        if (FULL_DIR / name).exists():
            st.append("full")
        status = ",".join(st) or "-"
        notes = (cfg.get("notes") or "")[:50]
        gated = " (gated)" if cfg.get("gated") else ""
        print(f"{name:40s} {cfg['kind']+gated:14s} {approx:>10s}  {status:12s}  {notes}")


def cmd_status(args, registry, state):
    print(f"PAVLA root        : {ROOT}")
    print(f"Free on target FS : {human(free_bytes(ROOT))}")
    print(f"Sample dir        : {SAMPLE_DIR}  ({human(dir_size_bytes(SAMPLE_DIR))})")
    print(f"Full   dir        : {FULL_DIR}    ({human(dir_size_bytes(FULL_DIR))})")
    print(f"HF cache          : {HF_CACHE}    ({human(dir_size_bytes(HF_CACHE))})")
    print()
    print(f"{'NAME':40s} {'SAMPLE':>12s}  {'FULL':>14s}")
    for name in registry:
        s = dir_size_bytes(SAMPLE_DIR / name)
        f = dir_size_bytes(FULL_DIR / name)
        if s or f:
            print(f"{name:40s} {human(s):>12s}  {human(f):>14s}")


def _do_one_sample(name: str, cfg: dict, state: dict) -> None:
    target = SAMPLE_DIR / name
    kind = cfg["kind"]
    print(f"\n=== sample: {name}  ({kind}, approx {cfg.get('approx_gb') or '?'} GB) ===")

    if kind in ("none", "collection"):
        print(f"  skip — kind={kind}; see notes: {cfg.get('notes', '')}")
        stamp(state, name, "sample", status="skipped", reason=kind)
        return

    if kind == "custom":
        sample_cmd = cfg.get("sample_cmd")
        if not sample_cmd:
            print("  no sample_cmd defined; skipping")
            stamp(state, name, "sample", status="no_sample_cmd")
            return
        target.mkdir(parents=True, exist_ok=True)
        rc = subprocess.call(sample_cmd, shell=True, cwd=target)
        stamp(state, name, "sample", status="ok" if rc == 0 else "fail",
              rc=rc, bytes=dir_size_bytes(target))
        return

    # hf_dataset / hf_model
    repo_type = "dataset" if kind == "hf_dataset" else "model"
    try:
        hf_snapshot(cfg["repo"], repo_type, target,
                    allow_patterns=cfg.get("sample_patterns"))
        size = dir_size_bytes(target)
        print(f"  ok — {human(size)} on disk")
        stamp(state, name, "sample", status="ok", bytes=size)
    except Exception as e:
        msg = str(e)
        print(f"  FAIL: {msg.splitlines()[0]}")
        if "gated" in msg.lower() or "401" in msg or "403" in msg:
            print("  -> this repo is gated; run:  python3 download.py login")
            print("     and accept the dataset terms on huggingface.co")
        stamp(state, name, "sample", status="fail", error=msg[:300])


def cmd_sample(args, registry, state):
    names = list(registry) if args.name == "all" else [args.name]
    for n in names:
        if n not in registry:
            print(f"unknown dataset: {n}", file=sys.stderr)
            continue
        _do_one_sample(n, registry[n], state)


def cmd_inspect(args, registry, state):
    name = args.name
    target = SAMPLE_DIR / name
    if not target.exists():
        sys.exit(f"no sample for {name} at {target}")
    print(f"sample dir : {target}")
    print(f"size       : {human(dir_size_bytes(target))}")
    print("top-level  :")
    for p in sorted(target.rglob("*"))[:50]:
        rel = p.relative_to(target)
        kind = "d" if p.is_dir() else "f"
        sz = "" if p.is_dir() else f"  {human(os.path.getsize(p))}"
        print(f"  [{kind}] {rel}{sz}")
    more = len(list(target.rglob("*"))) - 50
    if more > 0:
        print(f"  ... and {more} more entries")


def _do_one_full(name: str, cfg: dict, state: dict, assume_yes: bool) -> None:
    target = FULL_DIR / name
    kind = cfg["kind"]
    approx = cfg.get("approx_gb")
    print(f"\n=== full: {name}  ({kind}, approx {approx or '?'} GB) ===")

    if kind in ("none", "collection"):
        print(f"  skip — kind={kind}; see notes: {cfg.get('notes', '')}")
        return

    # space check
    free = free_bytes(target.parent if target.parent.exists() else ROOT)
    if approx is not None:
        need = int(approx * SAFETY_MARGIN * 1024**3)
        print(f"  free: {human(free)}    need ~{human(need)} (incl. {int((SAFETY_MARGIN-1)*100)}% margin)")
        if need > free:
            print("  REFUSED: not enough free space.")
            stamp(state, name, "full", status="refused_space", free=free, need=need)
            return
    else:
        print(f"  free: {human(free)}    need: unknown")
        if not assume_yes:
            ans = input("  size unknown — proceed? [y/N] ").strip().lower()
            if ans != "y":
                stamp(state, name, "full", status="user_aborted_unknown_size")
                return

    if not assume_yes:
        ans = input(f"  proceed downloading {name} to {target} ? [y/N] ").strip().lower()
        if ans != "y":
            stamp(state, name, "full", status="user_aborted")
            return

    if kind == "custom":
        cmd = cfg.get("custom_cmd")
        if not cmd:
            print("  no custom_cmd defined")
            stamp(state, name, "full", status="no_custom_cmd")
            return
        target.mkdir(parents=True, exist_ok=True)
        rc = subprocess.call(cmd, shell=True, cwd=target)
        stamp(state, name, "full", status="ok" if rc == 0 else "fail",
              rc=rc, bytes=dir_size_bytes(target))
        return

    repo_type = "dataset" if kind == "hf_dataset" else "model"
    try:
        hf_snapshot(cfg["repo"], repo_type, target, allow_patterns=None)
        size = dir_size_bytes(target)
        print(f"  ok — {human(size)} on disk")
        stamp(state, name, "full", status="ok", bytes=size)
    except Exception as e:
        msg = str(e)
        print(f"  FAIL: {msg.splitlines()[0]}")
        stamp(state, name, "full", status="fail", error=msg[:300])


def cmd_full(args, registry, state):
    names = list(registry) if args.name == "all" else [args.name]
    for n in names:
        if n not in registry:
            print(f"unknown dataset: {n}", file=sys.stderr)
            continue
        _do_one_full(n, registry[n], state, assume_yes=args.yes)


def cmd_login(args, registry, state):
    os.execvp("huggingface-cli", ["huggingface-cli", "login"])


# -------- main --------
def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list")
    sub.add_parser("status")

    sp = sub.add_parser("sample"); sp.add_argument("name")
    sp = sub.add_parser("inspect"); sp.add_argument("name")
    sp = sub.add_parser("full"); sp.add_argument("name"); sp.add_argument("--yes", action="store_true")
    sub.add_parser("login")

    args = p.parse_args()
    registry = load_registry()
    state = load_state()

    # write-perm warning (only relevant for sample/full)
    if args.cmd in ("sample", "full"):
        if not can_write(SAMPLE_DIR if args.cmd == "sample" else FULL_DIR):
            sys.exit(f"ERROR: cannot write under {ROOT}/vla_data — "
                     f"re-run with sudo, or fix CIFS mount (uid={os.getuid()},forceuid).")

    fns = {"list": cmd_list, "status": cmd_status, "sample": cmd_sample,
           "inspect": cmd_inspect, "full": cmd_full, "login": cmd_login}
    fns[args.cmd](args, registry, state)


if __name__ == "__main__":
    main()
