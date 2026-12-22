"""Bundle the reviewed report, selected raw archives and pinned benchmark snapshots."""

import argparse
import hashlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/CSE598_Project05_2527369_2616393.zip"


def archive_version(version: str) -> None:
    """Freeze an existing package and its matching reader copies without overwriting a release."""
    if not re.fullmatch(r"v\d+\.\d+", version):
        raise ValueError("Use a release label such as v1.1")
    destination = OUT.parent / "versions" / version
    with ZipFile(OUT) as package:
        copies = {
            f"{stem}_{version}.{ext}": package.read(f"reports/{stem}.{ext}")
            for stem in ("final_report", "decision_guide") for ext in ("pdf", "docx")
        }
    copies[f"{OUT.stem}_{version}.zip"] = OUT.read_bytes()
    destination.mkdir(parents=True, exist_ok=False)
    for name, data in copies.items():
        (destination / name).write_bytes(data)
    print(destination)


def snapshot(revision: str, *paths: str) -> dict[str, bytes]:
    data = subprocess.check_output(
        ["git", "archive", "--format=zip", revision, "--", *paths], cwd=ROOT
    )
    with ZipFile(io.BytesIO(data)) as archive:
        return {i.filename: archive.read(i) for i in archive.infolist() if not i.is_dir()}


def main() -> None:
    subprocess.run([sys.executable, "scripts/verify_submission.py"], cwd=ROOT, check=True)
    summary = "reports/generated/submission_analysis.json"
    metadata = json.loads((ROOT / summary).read_text())
    files = snapshot(metadata["source_commit"], "src", "configs", "pyproject.toml", "tests")
    files.update(snapshot(metadata["notebook_commit"], "notebooks", "scripts"))
    sources = [summary, "reports/SUBMISSION.md", "scripts/verify_submission.py",
               "scripts/submission_layout.py", "scripts/build_submission_figures.py",
               "scripts/build_submission_pdf.py", "scripts/build_submission_docx.py"]
    sources.extend(archive["path"] for archive in metadata["archives"].values())
    for stem in ("final_report", "decision_guide"):
        sources.extend(f"reports/{stem}.{ext}" for ext in ("md", "pdf", "docx"))
        text = (ROOT / "reports" / f"{stem}.md").read_text(encoding="utf-8")
        sources.extend("reports/" + path for path in re.findall(r"!\[.*?\]\((figures/[^)]+)\)", text))
    for name in sources:
        files[name] = (ROOT / name).read_bytes()
    files["README.md"] = files["reports/SUBMISSION.md"]
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    with ZipFile(OUT, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(name, data)
    print(f"{OUT}: {len(files)} files, {OUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", metavar="vX.Y", help="Freeze the current ZIP without rebuilding")
    args = parser.parse_args()
    if args.archive:
        archive_version(args.archive)
    else:
        main()
