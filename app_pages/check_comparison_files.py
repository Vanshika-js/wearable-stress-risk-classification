
from pathlib import Path

# Project root: the folder where this script is saved
PROJECT_ROOT = Path(__file__).resolve().parent

required_files = {
    "Comparison script": (
        PROJECT_ROOT / "scripts" / "compare_four_models_dev.py"
    ),
    "Comparison report": (
        PROJECT_ROOT / "FOUR_MODEL_COMPARISON_REPORT.md"
    ),
}

required_folders = {
    "Experiment results": (
        PROJECT_ROOT
        / "experiments"
        / "four_model_dev_A0_20261130"
    ),
}

print("=" * 55)
print("FOUR-MODEL COMPARISON FILE CHECK")
print("=" * 55)

missing = []

for name, path in required_files.items():
    if path.is_file():
        print(f"[FOUND]   {name}")
        print(f"         {path}")
    else:
        print(f"[MISSING] {name}")
        print(f"         {path}")
        missing.append(str(path))

for name, path in required_folders.items():
    if path.is_dir():
        print(f"[FOUND]   {name}")
        print(f"         {path}")

        # Show files inside the experiment folder
        files = list(path.rglob("*"))
        files = [f for f in files if f.is_file()]

        print(f"         Files inside: {len(files)}")

        for file in files:
            print(f"           - {file.relative_to(PROJECT_ROOT)}")
    else:
        print(f"[MISSING] {name}")
        print(f"         {path}")
        missing.append(str(path))

print("\n" + "=" * 55)

if missing:
    print("RESULT: Some files or folders are missing.")
    print("\nMissing paths:")
    for path in missing:
        print(f" - {path}")
else:
    print("RESULT: All required comparison files are present.")

print("=" * 55)
