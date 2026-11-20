"""Inject results into docs/template.html -> docs/index.html (static, GitHub Pages ready).
Pass an output path as argv[1] to also write a body-only copy (for embedding)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
data = json.load(open(ROOT / "docs/data.json"))
data["shrink"] = json.load(open(ROOT / "results/shrinkage_check.json"))
body = (ROOT / "docs/template.html").read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
head, rest = body.split("</style>", 1)
page = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        + head + "</style>\n</head>\n<body>\n" + rest + "\n</body>\n</html>\n")
(ROOT / "docs/index.html").write_text(page)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(body)
print("wrote docs/index.html", len(page))
