"""Pack the Milestone 4 code submission: the main notebook, the package source and its dependencies.

Usage:
    uv run python scripts/pack_submission.py   # writes out/cs1090a_ms4_group38.zip

The files come from `git archive HEAD`, so only committed files can enter: no data, no `.env`.
The notebook downloads the data pack itself (its first code cell) and imports `src/` from the
zip. Canvas takes at most 50 MB.
"""

import io
import subprocess
import tarfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "cs1090a_ms4_group38"
NOTEBOOK = ("ms4.ipynb", "cs1090a_ms4_main_group38.ipynb")
KEEP = ("src/", "pyproject.toml", "uv.lock", "README.md", "LICENSE")
LIMIT_MB = 50


def requirements() -> str:
    """The runtime dependencies of pyproject.toml, one per line, for `pip install -r`."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    return "\n".join(project["dependencies"]) + "\n"


if __name__ == "__main__":
    tracked = ["git", "status", "--porcelain", "--", NOTEBOOK[0], "src", "pyproject.toml"]
    dirty = subprocess.run(tracked, cwd=ROOT, check=True, capture_output=True, text=True).stdout
    if dirty:
        raise SystemExit(f"commit first, the zip is built from HEAD:\n{dirty}")
    archive = subprocess.run(["git", "archive", "--format=tar", "HEAD"], cwd=ROOT, check=True,
                             capture_output=True).stdout  # fmt: skip
    out = ROOT / "out" / f"{NAME}.zip"
    out.parent.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar, \
            zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:  # fmt: skip
        for member in tar.getmembers():
            if not member.isfile():
                continue
            if member.name == NOTEBOOK[0]:
                z.writestr(f"{NAME}/{NOTEBOOK[1]}", tar.extractfile(member).read())  # type: ignore[union-attr]
            elif member.name.startswith(KEEP):
                z.writestr(f"{NAME}/{member.name}", tar.extractfile(member).read())  # type: ignore[union-attr]
        z.writestr(f"{NAME}/requirements.txt", requirements())
    size = out.stat().st_size / 1e6
    print(f"wrote {out} ({size:.1f} MB)")
    if size > LIMIT_MB:
        raise SystemExit(f"over the {LIMIT_MB} MB limit")
