"""Rebuild replay and training statistics from a numeric-only, ordered fixture."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import reward_audit as audit

FIXTURE = Path(__file__).parent / "results" / "numeric"
HEADER = ["group", "answer", "trained", "original", "penalty", "t1_1", "t1_2", "t1_3",
          "t1_4", "t0_1", "t0_2", "self_talk_1", "self_talk_2"]


def export(data: Path, folder: Path):
    """Explicit allowlist only. Never export text, API responses or source IDs."""
    settings = audit.validate_labels(data, "t1", "t0")
    ids, x, talk = audit.table(data, "t1", "replay", 4)
    keys, z, _ = audit.table(data, "t0", "replay", 2)
    if settings["temperature"] != 1 or ids != keys or len(ids) < 2:
        raise SystemExit("need paired T1 and T0 samples")
    groups = {r["gid"]: r["episodes"] for r in audit.read_jsonl(data / "groups.jsonl")}
    used = {g for r in audit.read_jsonl(data / "trained.jsonl") for g in r["gids"]}
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HEADER)
        for i, gid in enumerate(ids):
            for j, ep in enumerate(groups[gid]):
                row = [i+1, j+1, int(gid in used), float(ep["reward"]), float(ep["penalty"]),
                       *x[i, j], *z[i, j], *np.nan_to_num(talk[i, j, :2], nan=-1)]
                if not np.isfinite(row).all():
                    raise ValueError("nonfinite numeric field")
                writer.writerow(row)
    aggregate = {"costs": [audit.cost_per_scoring(data, k) for k in ("t1", "t0")]}
    audit.add_control(aggregate, data, "t1")
    audit.write_json(folder / "aggregates.json", aggregate)


def load_fixture(folder: Path):
    raw = np.loadtxt(folder / "scores.csv", delimiter=",", skiprows=1)
    aggregate = json.loads((folder / "aggregates.json").read_text())
    n = int(raw[:, 1].max())
    rows = raw.reshape(-1, n, len(HEADER))
    ids = list(range(1, len(rows) + 1))
    if (not np.isfinite(rows).all() or not (rows[:, :, 0] == np.array(ids)[:, None]).all()
            or not (rows[:, :, 1] == np.arange(1, n+1)).all()
            or not (rows[:, :, 2] == rows[:, :1, 2]).all()):
        raise ValueError("invalid group or answer ordering")
    talk = rows[:, :, 11:13].copy()
    talk[talk == -1] = np.nan
    return ids, rows, talk, aggregate


def demo(folder: Path):
    ids, rows, _, aggregate = load_fixture(folder)
    config = {"model": "openai/gpt-oss-120b", "temperature": 1}
    return audit.pilot_summary(config, ids, len(ids), rows[:, :, 5:7], rows[:, :, 4],
                               ids, rows[:, :, 9:11], *aggregate["costs"])


def compute(folder: Path):
    ids, rows, talk, aggregate = load_fixture(folder)
    m, drawn = audit.replay_metrics(
        ids, rows[:, :, 5:9], talk, rows[:, :, 4], rows[:, :, 3], rows[:, 0, 2].astype(bool),
        ids, rows[:, :, 9:11], *aggregate.pop("costs"))
    m.update(aggregate)
    return m, drawn


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-from", type=Path, help="refresh numeric fixture from private logs")
    parser.add_argument("--out", type=Path, default=Path("results_reproduced"))
    parser.add_argument("--preflight", action="store_true", help="show the two-pass pilot only")
    args = parser.parse_args()
    if args.export_from:
        export(args.export_from, FIXTURE)
    if args.preflight:
        print(demo(FIXTURE))
        raise SystemExit(0)
    metrics, plot_data = compute(FIXTURE)
    audit.write_json(args.out / "metrics.json", metrics)
    (args.out / "results.md").write_text(audit.markdown(metrics))
    audit.figure(metrics, plot_data, args.out / "figure.png")
    print(f"Rebuilt results in {args.out}. Cost and duplicate-control summaries are supplied inputs.")
