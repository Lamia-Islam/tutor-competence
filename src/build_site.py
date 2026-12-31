"""Inject results into docs/template.html -> docs/index.html (static, GitHub Pages ready).
Pass an output path as argv[1] to also write a body-only copy (for embedding)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
data = json.load(open(ROOT / "docs/data.json"))
data = {k: data[k] for k in ("examples", "K", "H")}
get = lambda n: json.load(open(ROOT / f"results/{n}.json"))
three = lambda r, k: [r["real"][k]] + r["ci"][k]
settings = get("replication")["settings"] + get("eedi")["settings"]
data["settings"] = [dict(dataset=r["dataset"], tutor=r["tutor"], n=r["n"], brier=r["real"]["brier"], misfit=three(r, "misfit_rate"), chance=r["simulated"]["misfit_rate"],
                         full_fit=three(r, "full_fit"), recal_early=three(r, "recal_early"), auc=[r["real"]["misfit|" + s] for s in ("evidence", "confidence", "accuracy")]) for r in settings]
data["best_single"] = max(v for r in data["settings"] if r["dataset"] == "eedi" for v in r["auc"])
data["rating"] = {k: dict(learners=v["learners"]) for k, v in get("rating").items()}
data["stronger"] = [dict(where=r["where"], tutor=r["tutor"], **{k: r["value"][k] for k in ("old_gain", "L2", "L3", "mis_context", "chance_context")}) for r in get("stronger")["settings"]]
data["rating_context"] = get("rating_context")
data["rating_ability"], data["detector"] = get("rating_ability"), get("detector")
data["cold_start"] = {k: dict(gain=v["gain"], ci=v["ci"]) for k, v in get("cold_start").items()}
body = (ROOT / "docs/template.html").read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
head, rest = body.split("</style>", 1)
page = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        + head + "</style>\n</head>\n<body>\n" + rest + "\n</body>\n</html>\n")
(ROOT / "docs/index.html").write_text(page)
if len(sys.argv) > 1:
    Path(sys.argv[1]).write_text(body)
print("wrote docs/index.html", len(page))
