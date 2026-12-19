"""Record architecture, ELF and package facts from the ARM64 virtual target."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import struct
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def elf_facts(path: str) -> dict:
    resolved = os.path.realpath(path)
    with open(resolved, "rb") as handle:
        header = handle.read(20)
    if header[:4] != b"\x7fELF" or header[4] != 2 or header[5] != 1:
        raise ValueError(f"expected little-endian 64-bit ELF: {resolved}")
    _type, machine = struct.unpack("<HH", header[16:20])
    return {"path": path, "resolved": resolved, "sha256": sha256_file(resolved),
            "elf_type": int(_type), "e_machine": int(machine),
            "elf_machine": {62: "x86_64", 183: "AArch64"}.get(machine, f"unknown:{machine}")}


def compiled_file(module) -> str:
    path = Path(module.__file__)
    if path.suffix == ".so":
        return str(path)
    candidates = sorted(path.parent.rglob("*.so"))
    if module.__name__ == "onnxruntime":
        candidates = [item for item in candidates if "pybind11_state" in item.name] or candidates
    elif module.__name__ == "cv2":
        candidates = [item for item in candidates if item.name.startswith("cv2.")] or candidates
    if not candidates:
        raise FileNotFoundError(f"no compiled ELF found under {path.parent}")
    return str(candidates[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os_release = {}
    for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            os_release[key] = value.strip('"')
    nasm = np._core._multiarray_umath.__file__
    payload = {
        "schema": "glassid.arm64_environment.v1",
        "recorded": datetime.now().astimezone().isoformat(timespec="seconds"),
        "machine": platform.machine(), "uname_machine": os.uname().machine,
        "system": platform.system(), "release": platform.release(), "os_release": os_release,
        "python": platform.python_version(), "python_executable": sys.executable,
        "packages": {"numpy": np.__version__, "opencv": cv2.__version__, "onnxruntime": onnxruntime.__version__},
        "onnxruntime_providers": onnxruntime.get_available_providers(),
        "elf_files": [elf_facts(sys.executable), elf_facts(nasm), elf_facts(compiled_file(cv2)),
                      elf_facts(compiled_file(onnxruntime))],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"machine": payload["machine"], "python": payload["python"],
                      "packages": payload["packages"], "elf_machines": [x["elf_machine"] for x in payload["elf_files"]]}))
    if payload["machine"] != "aarch64" or os.uname().machine != "aarch64":
        raise SystemExit(1)
    if any(item["e_machine"] != 183 for item in payload["elf_files"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
