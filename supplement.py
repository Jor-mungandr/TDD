from slnr import replay, np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv, json, datetime


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    dest = Path("slnr_reports") / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dest.mkdir(parents=True)
    groups = {}
    for p in sorted(Path("experiments").glob("*/test_*/summary.csv")):
        d = p.parent
        c = json.loads((d / "config.json").read_text())
        if not c["folder"]:
            continue
        groups.setdefault((c["folder"], c["ap"], c["ue"], c["dt"]), []).append(
            (d, c["bs"])
        )
    summary = []
    with ProcessPoolExecutor(8) as pool:
        runs = []
        for (folder, ap, ue, dt), items in groups.items():
            bss = sorted(set(b for d, b in items))
            files = sorted(
                {r["file"] for d, b in items for r in read(d / "routes.csv")}
            )
            futures = [
                pool.submit(replay, (folder, ap, bss, ue, dt, files[i::2]))
                for i in range(2)
            ]
            runs.append((items, bss, futures))
        for items, bss, futures in runs:
            data = {k: v for f in futures for k, v in f.result().items()}
            for d, bs in items:
                rows = read(d / "routes.csv")
                for r in rows:
                    k, n, y = data[r["file"]]
                    assert int(r["seed"]) == k and int(r["frames"]) == n
                    r.pop("MMSE", None)
                    r["SLNR"] = y[bss.index(bs)]
                sub = dest / d.parent.name / d.name
                sub.mkdir(parents=True)
                write(sub / "routes.csv", rows)
                s = read(d / "summary.csv")[0]
                assert sum(int(r["frames"]) for r in rows) == int(s["frames"])
                s.pop("MMSE", None)
                for j in ("SLNR",):
                    s[j] = np.average(
                        [r[j] for r in rows], weights=[int(r["frames"]) for r in rows]
                    )
                write(sub / "summary.csv", [s])
                summary.append(dict(source=str(d), **s))
                write(dest / "comparison.csv", summary)
