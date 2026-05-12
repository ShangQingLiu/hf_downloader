#!/usr/bin/env python3
"""Validate datasets.yaml schema and (optionally) HF repo reachability.

Runs in CI:
    python3 ci/validate_registry.py            # schema-only
    python3 ci/validate_registry.py --check-hf # also HEAD the HF API for each repo
    python3 ci/validate_registry.py --diff BASE_SHA  # only check entries
                                                    # added/changed vs BASE_SHA
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "datasets.yaml"

ALLOWED_KINDS = {"hf_dataset", "hf_model", "custom", "collection", "none"}
REQUIRED_BY_KIND = {
    "hf_dataset": {"repo"},
    "hf_model":   {"repo"},
    "custom":     {"custom_cmd"},
    "collection": set(),
    "none":       set(),
}
KNOWN_FIELDS = {
    "kind", "repo", "gated", "approx_gb", "sample_patterns",
    "custom_cmd", "sample_cmd", "notes", "full_is_sample",
}


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())["datasets"]


def schema_errors(reg: dict) -> list[str]:
    errs: list[str] = []
    for name, cfg in reg.items():
        if not isinstance(cfg, dict):
            errs.append(f"{name}: not a mapping")
            continue
        kind = cfg.get("kind")
        if kind not in ALLOWED_KINDS:
            errs.append(f"{name}: kind={kind!r} not in {sorted(ALLOWED_KINDS)}")
            continue
        for req in REQUIRED_BY_KIND[kind]:
            if not cfg.get(req):
                errs.append(f"{name}: kind={kind} requires field '{req}'")
        unknown = set(cfg) - KNOWN_FIELDS
        if unknown:
            errs.append(f"{name}: unknown fields {sorted(unknown)}")
        if "approx_gb" in cfg and cfg["approx_gb"] is not None:
            if not isinstance(cfg["approx_gb"], (int, float)) or cfg["approx_gb"] < 0:
                errs.append(f"{name}: approx_gb must be a non-negative number or null")
        if "sample_patterns" in cfg and cfg["sample_patterns"] is not None:
            if not isinstance(cfg["sample_patterns"], list) or \
               not all(isinstance(p, str) for p in cfg["sample_patterns"]):
                errs.append(f"{name}: sample_patterns must be list[str]")
    return errs


def changed_entries(base_sha: str) -> set[str] | None:
    """Return set of dataset names changed vs BASE_SHA, or None if old file absent."""
    try:
        old = subprocess.check_output(
            ["git", "show", f"{base_sha}:datasets.yaml"],
            stderr=subprocess.DEVNULL, cwd=ROOT,
        ).decode()
    except subprocess.CalledProcessError:
        return None
    old_reg = yaml.safe_load(old).get("datasets", {})
    new_reg = load(REGISTRY)
    changed: set[str] = set()
    for k, v in new_reg.items():
        if old_reg.get(k) != v:
            changed.add(k)
    return changed


def check_hf_exists(repo: str, repo_type: str) -> tuple[bool, str]:
    """HEAD the HF API. 200=public, 401/403=gated-but-exists, 404=missing."""
    api = "datasets" if repo_type == "dataset" else "models"
    url = f"https://huggingface.co/api/{api}/{repo}"
    req = urllib.request.Request(url, method="GET")
    token = os.environ.get("HF_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return True, f"HTTP {r.status}"
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            return True, f"HTTP {e.code} (gated — exists)"
        return False, f"HTTP {e.code}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--check-hf", action="store_true",
                   help="HEAD the HuggingFace API for every hf_* entry")
    p.add_argument("--diff", metavar="BASE_SHA",
                   help="only HF-check entries added/changed vs BASE_SHA")
    args = p.parse_args()

    reg = load(REGISTRY)
    print(f"loaded {len(reg)} entries from {REGISTRY.relative_to(ROOT)}")

    errs = schema_errors(reg)
    for e in errs:
        print(f"  SCHEMA: {e}")
    if errs:
        print(f"\n{len(errs)} schema error(s)")
        return 1
    print("  schema: ok")

    if not args.check_hf:
        return 0

    targets = set(reg)
    if args.diff:
        diff = changed_entries(args.diff)
        if diff is None:
            print(f"  (no prior datasets.yaml at {args.diff}; checking all)")
        else:
            targets = diff
            print(f"  diff vs {args.diff}: {len(targets)} changed entries")

    failures = 0
    for name in sorted(targets):
        cfg = reg[name]
        if cfg["kind"] not in ("hf_dataset", "hf_model"):
            continue
        ok, msg = check_hf_exists(cfg["repo"],
                                  "dataset" if cfg["kind"] == "hf_dataset" else "model")
        status = "OK  " if ok else "FAIL"
        print(f"  {status}  {name:42s}  {cfg['repo']:55s}  {msg}")
        if not ok:
            failures += 1

    if failures:
        print(f"\n{failures} HF repo(s) unreachable")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
