"""Generate manuscript reference metrics from frozen public summaries.

No refitting, figure changes, patient data, or claims about an unseen manuscript.
Rates retain exact count fractions; blank means not applicable or undefined.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/publication_candidates/2026-12-11-manuscript-metrics"
LOCK = DEST / "sources.json"
FIELDS = ["scope", "condition", "method", "metric", "value", "unit", "numerator", "denominator", "source"]


def load():
    sources = json.loads(LOCK.read_text(encoding="utf-8"))
    out = {}
    for key, meta in sources.items():
        path = ROOT / meta["path"]
        data = path.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if blob != meta["git_blob"]:
            raise ValueError(f"Frozen input mismatch: {key}")
        if path.suffix == ".csv":
            out[key] = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
        else:
            out[key] = json.loads(data)
    return sources, out


def build():
    sources, d = load()
    rows = []

    def add(scope, condition, method, metric, value, unit, key, numerator="", denominator=""):
        rows.append(dict(zip(FIELDS, (scope, condition, method, metric, str(value), unit,
                                     str(numerator), str(denominator), sources[key]["path"]))))

    def count(s, c, m, metric, n, unit, key):
        add(s, c, m, metric, n, unit, key)

    def rate(s, c, m, metric, n, den, key):
        n, den = int(n), int(den)
        if not 0 <= n <= den:
            raise ValueError(f"Invalid rate: {s}/{c}/{metric}")
        add(s, c, m, metric, f"{n}/{den}" if den else "", "fraction", key, n, den)

    def decision(s, c, m, n, a, w, key):
        n, a, w = map(int, (n, a, w))
        if not 0 <= w <= a <= n:
            raise ValueError("Invalid decision counts")
        for metric, v in (("cases", n), ("certified", a), ("wrong_certified", w)):
            count(s, c, m, metric, v, "repeated_cases", key)
        rate(s, c, m, "coverage", a, n, key)
        rate(s, c, m, "selective_error", w, a, key)

    for r in d["fixed"]:
        s, c, m = r["dataset"] + "_fixed", "missing=" + r["missing"], r["method"]
        decision(s, c, m, r["cases"], r["accepted"], r["wrong"], "fixed")
        add(s, c, m, "mean_score_width", r["mean_score_width"], "score_units", "fixed")
    for r in d["shared"]:
        s, c, m = r["dataset"] + "_reference_assisted", "missing=" + r["missing"], r["method"]
        count(s, c, m, "cohorts", r["cohorts"], "repeated_cohorts", "shared")
        count(s, c, m, "evaluation_cases", r["evaluation_cases"], "repeated_cases", "shared")
        for metric in ("mean_lower", "mean_upper", "mean_width"):
            add(s, c, m, "ba_" + metric, r[metric], "fraction", "shared")
        if m == "Shared":
            decision(s, c, m, r["evaluation_cases"], r["invariant_accepted"], r["invariant_wrong"], "shared")
    m = d["primary"]
    c = m["counts"]
    s = "MILE_evaluation_only_672"
    count(s, "all", "protocol", "profiles", m["profile_gain"]["n"], "profiles", "primary")
    count(s, "all", "protocol", "scenarios", c["scenarios"], "repeated_scenarios", "primary")
    for method, a, w in (("Exact", c["exact"], c["exact_wrong"]), ("Box", c["box"], c["box_wrong"]),
                         ("Shared", c["shared_accepted"], c["shared_wrong"])):
        decision(s, "all", method, c["n"], a, w, "primary")
    count(s, "all", "Exact_minus_Box", "additional_certified", c["extra"], "repeated_cases", "primary")
    rate(s, "all", "Exact_minus_Box", "coverage_gain", c["extra"], c["n"], "primary")
    rate(s, "all", "Shared", "strict_ba_tightening", c["strict_shared_tightening"], c["scenarios"], "primary")
    add(s, "all", "Shared", "mean_ba_width_reduction", m["shared_width_reduction"]["mean"], "fraction", "primary")
    add(s, "all", "Shared", "median_invariant_coverage", m["shared_coverage"]["median"], "fraction", "primary")
    hist = d["historical"]["combined"]
    s = "MILE_historical_all_674"
    decision(s, "all", "Exact", hist["n"], hist["exact"], hist["wrong"], "historical")
    decision(s, "all", "Box", hist["n"], hist["box"], hist["box_wrong"], "historical")
    ref = d["ref"]
    s = "MILE_reference_sensitivity_640"
    count(s, "all", "protocol", "profiles", sum(ref["holdout"].values()), "profiles", "ref")
    count(s, "all", "protocol", "configurations", ref["reference_config_scenarios"], "repeated_configurations", "ref")
    for x in ref["results"]:
        condition = "references=" + x["reference_size"]
        decision(s, condition, "Shared", x["evaluation_cases"], x["accepted"], x["wrong"], "ref")
        for method, field in (("Shared", "mean_ba_width"), ("Independent", "mean_independent_ba_width")):
            add(s, condition, method, "ba_mean_width", x[field], "fraction", "ref")
    for x in d["platform"]["jobs"]["evaluate"]["result"]["results"]:
        if x["universe"] != "source_full":
            continue
        s = "MILE_platform_source_full"
        condition = x["model"]
        count(s, condition, "protocol", "missing_genes", x["unmapped_genes"], "genes", "platform")
        for method, metrics in (("Exact", x["exact"]), ("Box", x["box"]), ("Shared", x["shared"]["metrics"])):
            decision(s, condition, method, metrics["n"], metrics["accepted"], metrics["wrong"], "platform")
        for method, bounds in (("Exact", x["fixed_ba_bounds"]), ("Shared", x["shared"]["ba_bounds"])):
            add(s, condition, method, "ba_lower", bounds[0], "fraction", "platform")
            add(s, condition, method, "ba_upper", bounds[1], "fraction", "platform")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="new CSV; refuses overwrite")
    group.add_argument("--check", action="store_true", help="compare committed CSV to frozen sources")
    a = p.parse_args()
    rows = build()
    if a.check:
        with (DEST / "metrics.csv").open(newline="", encoding="utf-8") as f:
            got = list(csv.DictReader(f))
        if rows != got:
            raise ValueError("Manuscript metric export differs from frozen sources")
        print(f"Verified {len(rows)} manuscript metric rows; no model execution.")
    else:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
