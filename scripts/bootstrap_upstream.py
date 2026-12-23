from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
target = ROOT / "upstream"
if target.exists() and (target / "scripts" / "train.py").exists():
    print("USTM-1 source already present")
else:
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Mingaycat/USTM-1.git", str(target)], check=True)
print("Original source cloned locally; upstream repository is not modified.")
