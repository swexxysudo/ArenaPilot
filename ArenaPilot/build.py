"""Build the Windows executable. Only --local includes the personal demo."""

import argparse
from pathlib import Path
import subprocess, sys

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    data = Path(__file__).parent / "royalbot" / "data"
    local = {"example.mp4", "labels.npz", "hand_extra.npz", "vision19.dll"}
    assets = []
    for path in sorted(data.iterdir()):
        if path.name in local and not args.local:
            continue
        if path.name == "notices":
            dest = "royalbot/data/notices"
        elif path.name in local or path.suffix in {".npz", ".onnx", ".txt", ".json"}:
            dest = "royalbot/data"
        else:
            continue
        if path.suffix == ".onnx" and path.stat().st_size < 1024:
            parser.error(f"{path.name} is missing model data. Run git lfs pull.")
        assets.extend(["--add-data", f"royalbot/data/{path.name}:{dest}"])
    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--workpath",
            "../build19",
            "--onefile",
            "--windowed",
            "--name",
            "ArenaPilot",
            "--icon",
            "app.ico",
            *assets,
            "--collect-binaries",
            "onnxruntime",
            "--exclude-module",
            "scipy",
            "--exclude-module",
            "matplotlib",
            "--exclude-module",
            "tkinter",
            "--exclude-module",
            "PIL",
            "--exclude-module",
            "pytest",
            "--exclude-module",
            "IPython",
            "--exclude-module",
            "torch",
            "--exclude-module",
            "pandas",
            "--exclude-module",
            "onnx",
            "--exclude-module",
            "sklearn",
            "--noupx",
            "start.py",
        ],
        cwd=Path(__file__).parent,
        check=True,
    )
