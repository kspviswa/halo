"""Combine leak.json and fidelity.json for every system into one markdown report.

    python report.py predictions.jsonl=anamika base.jsonl=qwen3-prompted \
                     baseline_noop.jsonl=no-op baseline_redact.jsonl=redact

Each argument is `<predictions file>=<label>`. The scorer runs on each file in turn, so
the report is reproducible from the prediction files alone — no GPU, no model, no network.
"""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent


def score(pred: Path, tag: str) -> dict:
    leak_path = pred.with_suffix(f".{tag}.leak.json")
    fid_path = pred.with_suffix(f".{tag}.fid.json")
    subprocess.run([sys.executable, str(HERE / "score_leak.py"),
                    "--pred", str(pred), "--out", str(leak_path)], check=True,
                   capture_output=True)
    subprocess.run([sys.executable, str(HERE / "score_fidelity.py"),
                    "--pred", str(pred), "--out", str(fid_path)], check=True,
                   capture_output=True)
    return {"leak": json.load(open(leak_path)), "fid": json.load(open(fid_path))}


def main() -> None:
    systems = []
    for arg in sys.argv[1:]:
        path, _, label = arg.partition("=")
        systems.append((label or Path(path).stem, Path(path)))

    results = [(label, score(path, label.replace(" ", "-"))) for label, path in systems]

    lines = [
        "| System | Leak rate | Rows fully clean | Token F1 | Retention | Length ratio |",
        "|---|---|---|---|---|---|",
    ]
    for label, r in results:
        lines.append(
            f"| {label} | {r['leak']['leak_rate']:.2%} | {r['leak']['row_clean_rate']:.1%} "
            f"| {r['fid']['token_f1']['mean']:.3f} | {r['fid']['retention_mean']:.3f} "
            f"| {r['fid']['length_ratio']:.2f} |"
        )

    print("\n".join(lines))

    # Per-label leak for the trained model, the number the paper table breaks out.
    if results:
        label, r = results[0]
        print(f"\n### {label} — leak by label type\n")
        print("| Label | Planted | Leaked | Rate |")
        print("|---|---|---|---|")
        for name, d in sorted(r["leak"]["by_label"].items(),
                              key=lambda kv: -kv[1]["rate"]):
            if d["leaked"]:
                print(f"| {name} | {d['total']} | {d['leaked']} | {d['rate']:.2%} |")

    out = Path("report.md")
    out.write_text("\n".join(lines) + "\n")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
