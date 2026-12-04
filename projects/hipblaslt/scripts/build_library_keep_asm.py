#!/usr/bin/env python3
"""Build a gfx950 tensile library and keep the generated assembly.

This is the TensileCreateLibrary invocation used for the 103-kernel MXFP8
libraries, plus --keep-build-tmp. Without that flag each .s is deleted after
it is assembled and build_tmp is removed.

The measured libraries (library-du128-113 and library-du128-113-develop) are
left in place. Defaults write siblings with a -keepasm suffix.

Examples:
  build_library_keep_asm.py --arm both
  build_library_keep_asm.py --arm branch --jobs 16
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

SCALE = Path(
    "/home/muzasyed/Journey/Workspace/MXFP8VsFP8/du128-pgr2-scheduling"
    "/2026_11_04/scale-prefetch"
)
PY = "/tmp/mxfp8-stacked-venv/bin/python"
LOGIC = SCALE / "logic-du128-113"

ARMS = {
    "branch": {
        "worktree": Path(
            "/home/muzasyed/Journey/Workspace/worktrees/mxfp8-incremental-baseline"
        ),
        "output": SCALE / "library-du128-113-keepasm",
    },
    "develop": {
        "worktree": Path(
            "/home/muzasyed/Journey/Workspace/worktrees/upstream-develop-90ef5ad"
        ),
        "output": SCALE / "library-du128-113-develop-keepasm",
    },
}


def py_env(worktree: Path) -> dict:
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONPATH"] = f"{worktree}/projects/hipblaslt/tensilelite:/tmp/plsin-pydeps"
    env["CCACHE_DISABLE"] = "1"
    env["ROCISA_BACKEND"] = "rocisa"
    return env


def build(name: str, worktree: Path, logic: Path, output: Path, jobs: int) -> Path:
    create = worktree / "projects/hipblaslt/tensilelite/tensilelite/bin/TensileCreateLibrary"
    if not create.is_file():
        raise SystemExit(f"missing TensileCreateLibrary: {create}")
    if not logic.is_dir():
        raise SystemExit(f"missing logic directory: {logic}")
    gfx = output / "library" / "gfx950"
    if gfx.is_dir() and list(gfx.glob("*.co")):
        raise SystemExit(f"refusing to overwrite {output}")
    if output.exists():
        raise SystemExit(f"refusing to overwrite incomplete {output}")
    head = subprocess.run(
        ["git", "-c", "gc.auto=0", "-C", str(worktree), "rev-parse", "--short=12", "HEAD"],
        text=True, stdout=subprocess.PIPE, check=True).stdout.strip()
    log = output.with_suffix(".build.log")
    cwd = Path(f"/tmp/keepasm-{name}-cwd")
    cwd.mkdir(parents=True, exist_ok=True)
    command = [
        PY, "-u", str(create),
        "--architecture", "gfx950",
        "--code-object-version", "4",
        "--library-format", "msgpack",
        "--jobs", str(jobs),
        "--no-enumerate",
        "--keep-build-tmp",
        str(logic), str(output), "HIP",
    ]
    print(f"building {name} from {head}", flush=True)
    print(" ".join(command), flush=True)
    with log.open("w") as fh:
        proc = subprocess.run(
            command, cwd=cwd, env=py_env(worktree),
            stdout=fh, stderr=subprocess.STDOUT, check=False)
    assemblies = list(output.glob("build_tmp/**/assembly/*.s"))
    if proc.returncode != 0 or not list(gfx.glob("*.co")) or not assemblies:
        raise SystemExit(
            f"{name} failed rc={proc.returncode} co={list(gfx.glob('*.co'))} "
            f"asm={len(assemblies)} log={log}")
    print(f"{name}: {len(assemblies)} assembly files under {assemblies[0].parent}", flush=True)
    print(f"{name} log {log}", flush=True)
    return assemblies[0].parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("branch", "develop", "both"), default="both")
    parser.add_argument("--logic", type=Path, default=LOGIC)
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output directory. Only valid with a single --arm.")
    args = parser.parse_args()
    names = ("branch", "develop") if args.arm == "both" else (args.arm,)
    if args.output is not None and len(names) != 1:
        raise SystemExit("--output requires a single --arm")
    for name in names:
        spec = ARMS[name]
        output = args.output if args.output is not None else spec["output"]
        build(name, spec["worktree"], args.logic, output, args.jobs)
    print("KEEPASM_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
