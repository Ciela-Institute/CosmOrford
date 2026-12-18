#!/usr/bin/env python3
"""Sync offline W&B runs for HOS-NPE compression and inference pages."""

import argparse
import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _sync_path(path: Path, project: str, entity: str, dry_run: bool) -> None:
    if not path.exists():
        print(f"Skip missing path: {path}")
        return
    cmd = [
        sys.executable,
        "-m",
        "wandb",
        "sync",
        "--include-offline",
        "--mark-synced",
        "--entity",
        entity,
        "--project",
        project,
        str(path),
    ]
    print("+", " ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)


def _collect_sync_targets(root: Path, run_glob: str, include_synced: bool = False):
    targets = []
    # Prefer concrete run folders so wandb CLI does not skip parent "wandb" dirs.
    patterns = [
        f"{run_glob}/**/wandb/offline-run-*",
        f"{run_glob}/**/wandb/run-*",
    ]
    for pat in patterns:
        for p in sorted(root.glob(pat)):
            if p.is_dir():
                targets.append(p)
    # Stable unique order
    uniq = []
    seen = set()
    for p in targets:
        s = str(p)
        if s not in seen:
            seen.add(s)
            if include_synced or not any(p.glob("run-*.wandb.synced")):
                uniq.append(p)
    return uniq


def _run_glob_to_regex(run_glob: str) -> re.Pattern:
    # Minimal glob-to-regex for filtering W&B logger names in debug logs.
    # Supports '*' as wildcard and escapes all other regex chars.
    escaped = re.escape(run_glob).replace(r"\*", ".*")
    return re.compile(f"^{escaped}$")


def _collect_repo_local_wandb_targets_for_glob(
    run_glob: str, include_synced: bool = False
):
    targets = []
    repo_wandb = REPO_ROOT / "wandb"
    if not repo_wandb.exists():
        return targets
    pat = _run_glob_to_regex(run_glob)
    for p in sorted(repo_wandb.glob("offline-run-*")):
        if not p.is_dir():
            continue
        if not include_synced and any(p.glob("run-*.wandb.synced")):
            continue
        debug_log = p / "logs" / "debug.log"
        if not debug_log.exists():
            continue
        txt = debug_log.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"'name':\s*'([^']+)'", txt)
        if not m:
            continue
        logger_name = m.group(1)
        if pat.match(logger_name):
            targets.append(p)
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync offline W&B runs for HOS-NPE")
    parser.add_argument("--entity", default="cosmostat")
    parser.add_argument("--compression-project", default="neurips-wl-challenge-hos-compression")
    parser.add_argument("--inference-project", default="neurips-wl-challenge-hos-npe")
    parser.add_argument("--compression-root", default=str(Path.home() / "experiments" / "checkpoints"))
    parser.add_argument("--inference-root", default=str(Path.home() / "experiments" / "npe_results"))
    parser.add_argument("--run-glob", default="hos_npe*")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--include-synced",
        action="store_true",
        help="Include runs that already have run-*.wandb.synced markers",
    )
    parser.add_argument(
        "--sync-inference-backfill",
        action="store_true",
        help="Create offline NPE wandb runs from results.json + posterior artifacts before sync",
    )
    parser.add_argument("--backfill-overwrite", action="store_true")
    args = parser.parse_args()

    compression_root = Path(args.compression_root)
    inference_root = Path(args.inference_root)

    matched_compression = _collect_sync_targets(
        compression_root, args.run_glob, include_synced=args.include_synced
    )
    # Compression jobs in this campaign emit offline runs under repo-local ./wandb.
    matched_compression.extend(
        _collect_repo_local_wandb_targets_for_glob(
            args.run_glob, include_synced=args.include_synced
        )
    )
    matched_inference = _collect_sync_targets(
        inference_root, args.run_glob, include_synced=args.include_synced
    )

    if args.sync_inference_backfill:
        backfill_script = Path(__file__).with_name("backfill_hos_npe_inference_wandb.py")
        backfill_cmd = [
            sys.executable,
            str(backfill_script),
            "--results-root",
            str(inference_root),
            "--run-glob",
            args.run_glob,
            "--entity",
            args.entity,
            "--project",
            args.inference_project,
        ]
        if args.backfill_overwrite:
            backfill_cmd.append("--overwrite")
        print("+", " ".join(backfill_cmd))
        if not args.dry_run:
            subprocess.run(backfill_cmd, check=True)
        matched_inference = _collect_sync_targets(
            inference_root, args.run_glob, include_synced=args.include_synced
        )

    if not matched_compression and not matched_inference:
        print("No W&B offline directories found.")
        return

    for p in matched_compression:
        _sync_path(p, args.compression_project, args.entity, args.dry_run)
    for p in matched_inference:
        _sync_path(p, args.inference_project, args.entity, args.dry_run)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f"ERROR: command failed with exit {exc.returncode}", file=sys.stderr)
        raise
