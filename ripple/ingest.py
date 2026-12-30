"""Send a folder of Markdown files to the running service.

Usage: python -m ripple.ingest FOLDER [URL]      Files that are gone from the folder are not deleted.
"""
import json, sys, urllib.request
from pathlib import Path

folder = Path(sys.argv[1])
url = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8000"
docs = {p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8") for p in sorted(folder.rglob("*.md"))}
if not docs:
    sys.exit(f"No .md files in {folder}")
request = urllib.request.Request(url + "/documents", json.dumps({"documents": docs}).encode(),
                                 {"Content-Type": "application/json"}, method="PUT")
print(len(docs), "pages sent.", urllib.request.urlopen(request).read().decode())
