#!/usr/bin/env python
"""Move a coil away from a synthetic sensor in one Stage-2 penalty step."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import run_stage2


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    equilibrium = here.parents[1] / "tests/test_files/wout_LandremanPaul2021_QA_lowres.nc"
    with TemporaryDirectory() as output:
        code = run_stage2.main([
            "--device-spec", str(here / "synthetic_device.json"),
            "--equilibrium-path", str(equilibrium),
            "--hardware-keepout-backend", "point_cloud",
            "--hardware-keepout-json", str(here / "synthetic_cloud.json"),
            "--constraint-method", "penalty",
            "--filament-only", "--nphi", "8", "--ntheta", "8",
            "--num-quadpoints", "16", "--maxiter", "1",
            "--output-root", output,
        ])
        if code:
            raise SystemExit(code)
        result = json.loads((Path(output) / "results.json").read_text())

    # Reaching the iteration cap is expected. The initially overlapping
    # sensor must be outside the sampled coil channel after the step.
    clearance = result["HARDWARE_KEEPOUT_PROXY_MIN_CLEARANCE_M"]
    if result["iterations"] != 1 or clearance is None or clearance <= 0:
        raise RuntimeError(f"Sensor still obstructed or step failed: {result['TERMINATION_MESSAGE']}")
    print(f"Sampled sensor clearance after one Stage-2 step: {clearance:.3f} m")
