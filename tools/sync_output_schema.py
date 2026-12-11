"""Ship the plot output dictionary with the browser and the Python package."""
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]
for source in (ROOT / "r/inst/schema").glob("*.json"):
    for directory in ("r/pkgdown/assets/app", "src/core/python/src/resolve_core"):
        copyfile(source, ROOT / directory / source.name)
