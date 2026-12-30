"""Write the FastAPI documentation of one date to a folder. Usage: python stage2/export_docs.py REPO DATE FOLDER"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "stage1"))
from reach import git, snapshot

repo, date, folder = sys.argv[1:]
pages, _ = snapshot(repo, date)
for path, sha in pages.items():
    out = Path(folder) / path.removeprefix("docs/en/docs/")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(git(repo, "cat-file", "blob", sha), encoding="utf-8", newline="\n")
print(len(pages), "pages in", folder)
