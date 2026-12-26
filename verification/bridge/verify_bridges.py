#!/usr/bin/env python3
"""Live differential bridge runner for StrategizeVerify.

Invokes `/usr/local/bin/Rscript --vanilla bridge/verify_bridges.R` under strict single-thread CPU
limits so the real R and JAX functions inside `../strategize/R/` are executed directly against
the formal specifications proved in Lean 4 (`StrategizeVerify`).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def main() -> int:
    bridge_dir = Path(__file__).resolve().parent
    r_script = bridge_dir / "verify_bridges.R"
    rscript_bin = os.environ.get("RSCRIPT") or (
        "/usr/local/bin/Rscript" if Path("/usr/local/bin/Rscript").is_file() else shutil.which("Rscript")
    )
    if not rscript_bin:
        raise SystemExit("ERROR: Rscript executable not found")

    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "JAX_PLATFORMS": "cpu",
        }
    )

    proc = subprocess.run(
        [rscript_bin, "--vanilla", str(r_script)],
        cwd=str(bridge_dir.parent),
        env=env,
        text=True,
        capture_output=True,
    )
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.stderr:
        # Filter routine JAX/pkgload startup chatter unless an error occurred
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)

    if proc.returncode != 0:
        raise SystemExit(f"Live R/JAX bridge failed with exit code {proc.returncode}")

    match = re.search(r"^PASS\s+live R/JAX differential bridge verified (\d+) assertions", proc.stdout, re.M)
    if not match or int(match.group(1)) < 250:
        raise SystemExit("Live R/JAX bridge did not report expected PASS summary")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
