"""Packs the long training for Kaggle: python scripts/cloud_pack.py

Makes runs/cloud/football-save.zip, to upload as a private dataset, and runs/cloud/football.ipynb, the notebook. Only after the training has stopped.
"""

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN, OUT = ROOT / "runs" / "long", ROOT / "runs" / "cloud"
STEPS = ["""%%capture
!pip install -q warp-lang==1.20.1""", """import glob, os, subprocess, sys
HOURS = 8.5  # it saves and stops by itself after this long

code = sorted(glob.glob("/kaggle/input/**/cloud_train.py", recursive=True))
assert code, "Add the dataset with the save: Add Input, Your Work, Datasets"
home, here = code[0].rsplit("/", 1)[0], "/tmp/football_run"  # the input folder is read-only
os.makedirs(here, exist_ok=True)
subprocess.run(["cp", "-r", "--no-preserve=mode", home + "/cloud_train.py", home + "/football", home + "/rivals", here], check=True)
run = subprocess.Popen([sys.executable, "-u", "/tmp/football_run/cloud_train.py", "/kaggle/input", "/kaggle/working/save", "--hours", str(HOURS)],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in run.stdout:
    print(line, end="", flush=True)
assert run.wait() == 0, "It broke, see the lines above"
"""]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    if not (RUN / "STOP").exists():
        raise SystemExit("runs/long has not been stopped")
    with zipfile.ZipFile(OUT / "football-save.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as pack:
        pack.write(ROOT / "scripts" / "cloud_train.py", "cloud_train.py")
        for name in ("__init__", "game", "learn", "players", "arena"):
            pack.write(ROOT / "football" / f"{name}.py", f"football/{name}.py")
        for name in ("state.pt", "run.json", "rules.json"):
            pack.write(RUN / name, f"save/{name}")
        for file in RUN.glob("seed*/*.pt"):
            pack.write(file, f"save/{file.parent.name}/{file.name}")
        for name, files in {"hydra": "runs/finish/seed{}/1000.pt", "griffin": "runs/long/seed{}/0803.pt"}.items():
            for k, seed in enumerate((71, 72)):
                pack.write(ROOT / files.format(seed), f"rivals/{name}-{k + 1}.pt")
    cells = [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.splitlines(keepends=True)} for s in STEPS]
    book = {"cells": cells, "nbformat": 4, "nbformat_minor": 4,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True, "language": "python", "sourceType": "notebook"}}}  # fmt: skip
    (OUT / "football.ipynb").write_text(json.dumps(book, indent=1), encoding="utf-8")
    print(f"{(OUT / 'football-save.zip').stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
