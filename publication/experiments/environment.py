"""Record the machine and software the project ran on, for the paper's implementation details.

The machine is read with ``system_profiler`` and ``sw_vers`` (``sysctl`` is blocked inside the
sandbox); every result of the project was produced on this one laptop (D4).
Writes ``results/publication/environment.json``.

Run: ``uv run --no-sync python publication/experiments/environment.py``
"""

from __future__ import annotations

import json
import platform
import re
import subprocess

from solar_fault_classification.paths import RESULTS


def profiler() -> dict[str, str]:
    out = subprocess.run(
        ["system_profiler", "SPHardwareDataType"], capture_output=True, text=True, check=True
    ).stdout
    fields = dict(re.findall(r"^\s*([A-Za-z ]+):\s*(.+)$", out, flags=re.M))
    return {k.strip(): v.strip() for k, v in fields.items()}


def main() -> None:
    hw = profiler()
    os_version = subprocess.run(
        ["sw_vers", "-productVersion"], capture_output=True, text=True, check=True
    ).stdout.strip()
    memory = hw.get("Memory", "")
    env = {
        "machine": hw.get("Model Name", ""),
        "model_identifier": hw.get("Model Identifier", ""),
        "cpu": hw.get("Chip", ""),
        "memory_gb": memory.split()[0] if memory else "",
        "os": f"macOS {os_version}",
        "arch": platform.machine(),
        "note": "CPU only; every training run of the project used this machine (D4, D31)",
    }
    out = RESULTS / "publication" / "environment.json"
    out.write_text(json.dumps(env, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(env, indent=1))


if __name__ == "__main__":
    main()
