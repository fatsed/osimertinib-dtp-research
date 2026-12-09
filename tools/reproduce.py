"""Run release checks without replacing archived evidence."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "data/input_manifest.json").read_text())
RESEARCH = ROOT / "research"


def read_json(path):
    return json.loads(Path(path).read_text())


def verify_input(path, expected, git_blob=False):
    path = Path(path).resolve()
    if git_blob:
        h = hashlib.sha1()
        h.update(f"blob {path.stat().st_size}\0".encode())
    else:
        h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"Input checksum mismatch: {path.name}")
    return path


def compare(a, b, label):
    """Compare a selected archived value, retaining exact integer counts."""
    if isinstance(a, bool) or isinstance(b, bool):
        ok = type(a) is type(b) and a == b
    elif isinstance(a, int) and isinstance(b, int):
        ok = a == b
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        ok = math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)
    elif isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            raise ValueError(f"{label}: keys differ")
        for key in a:
            compare(a[key], b[key], f"{label}.{key}")
        return
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError(f"{label}: lengths differ")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{label}[{i}]")
        return
    else:
        ok = a == b
    if not ok:
        raise ValueError(f"{label}: {a!r} != {b!r}")


def run(out, name, args):
    cmd = [str(x) for x in args]
    result = subprocess.run(cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    (out / f"{name}.log").write_text(result.stdout, encoding="utf-8")
    result.check_returncode()


def source_checks(out, source):
    manifest = verify_input(ROOT / MANIFEST["sample_manifest"]["path"],
                            MANIFEST["sample_manifest"]["sha256"])
    wash, shift, solvers = (out / name for name in ("washout.json", "shared.json", "solvers.json"))
    run(out, "washout", [sys.executable, RESEARCH / "base_study/washout_gate.py",
                         "--rna", source, "--manifest", manifest, "--out", wash])
    run(out, "shared", [sys.executable, RESEARCH / "shared_shift/run_gate.py",
                        source, manifest, shift])
    run(out, "solvers", [sys.executable, RESEARCH / "contribution_audit/verify.py",
                         source, manifest, shift, solvers])
    expected = read_json(RESEARCH / "base_study/washout_results_summary.json")
    actual = {r["method"]: r for r in read_json(wash)["summary"]}
    for r in expected["summary"]:
        got = actual[r["method"]]
        for key in ("pooled_ba", "macro_line_auc", "dtp_correct"):
            compare(got[key], r[key], f'{r["method"]}.{key}')
        for field, key in (("fold_ba", "ba"), ("fold_auc", "auc"), ("fold_dtp_recall", "dtp_recall")):
            compare([x[key] for x in got["folds"]], r[field], f'{r["method"]}.{field}')
    expected = read_json(RESEARCH / "shared_shift/summary.json")
    rows = read_json(shift)["rows"]
    compare(len(rows), expected["feasible_cohorts"], "shared case count")
    compare(sum(r["cutoff_status"] == "exact" for r in rows), expected["feasible_cohorts"], "exact cutoff count")
    for r in expected["results"]:
        group = [x for x in rows if x["k"] == r["missing"]]
        compare(len(group), r["cohorts"], "mask cohorts")
        for k, old in (("raw_accepted", "raw_accepted"), ("raw_wrong", "raw_wrong"),
                       ("raw_dtp_correct", "raw_dtp_correct"), ("accepted", "shared_accepted"),
                       ("wrong", "shared_wrong"), ("dtp_correct", "shared_dtp_correct")):
            compare(sum(x[k] for x in group), r[old], f'shared {r["missing"]}.{old}')
        for key, prefix in (("exact", "exact"), ("outer", "independent")):
            for i, suffix in enumerate(("lower", "upper")):
                compare(statistics.mean(x[key][i] for x in group), r[f"{prefix}_{suffix}"], f"shared {key}.{suffix}")
        compare(sum(x["exact"][0] > x["outer"][0] for x in group), r["tighter_lower"], "tighter lower")
    expected = read_json(RESEARCH / "contribution_audit/summary.json")
    got = read_json(solvers)
    for key in ("real_cases", "synthetic_cases"):
        compare(got[key], expected[key], key)
    compare(len(got["reference_checks"]), expected["reference_cases"], "reference cases")
    compare(sum(r["passes"] for r in got["reference_checks"]), expected["reference_cases_pass"], "reference passes")
    for r in expected["masks"]:
        for method, old in (("hull", "exact"), ("dp", "exact"), ("chain", "exact"), ("box", "box")):
            row = next(x for x in got["summary"] if x["k"] == r["k"] and x["method"] == method)
            for key, ref in (("n", "n"), ("accepted", old), ("dtp_correct", old + "_dtp")):
                compare(row[key], r[ref], f"{method}.{r['k']}.{key}")
    return "archived source model metrics, shared bounds and solver counts matched"


def target_checks(out, source, target):
    dest = out / "external_alias.json"
    run(out, "external_alias", [sys.executable, RESEARCH / "rank_completion/alias_transfer_audit.py", source, target, dest])
    got = read_json(dest)
    expected = read_json(RESEARCH / "rank_completion/external_alias_summary.json")
    compare(got["source_control_envelope"], expected["source_control_envelope"], "source envelope")
    for group in ("raw", "corrected"):
        rows = got[group]["rows"]
        compare([r["gsm"] for r in rows], [r["gsm"] for r in expected["rows"]], "sample order")
        for r, old in zip(rows, expected["rows"]):
            lo, hi = (old["lo"], old["hi"]) if group == "raw" else (old["corrected"], old["corrected"])
            compare([r["lower"], r["upper"]], [lo, hi], f"{group}.{r['gsm']}")
        audit = got[group + "_audit"]
        compare(audit["cutoff_status"], "exact", "cutoff status")
        for key in ("auc_bounds", "ba_zero_bounds", "shared_ba_bounds", "shared_calls", "perfect_threshold_interval"):
            compare(audit[key], expected[group][key], f"{group}.{key}")
        compare(audit["cutoff"], expected[group]["shared_cutoff"], "shared cutoff")
    return "archived target score extrema and shared-threshold diagnostics matched"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("core", "source", "target", "khan"))
    p.add_argument("--out", type=Path, required=True, help="new output directory")
    p.add_argument("--source", type=Path)
    p.add_argument("--target", type=Path)
    p.add_argument("--khan-dir", type=Path)
    a = p.parse_args()
    source = target = None
    if a.mode in ("source", "target"):
        if a.source is None:
            p.error("--source is required")
        source = verify_input(a.source, MANIFEST["source"]["sha256"])
    if a.mode == "target":
        if a.target is None:
            p.error("--target is required")
        target = verify_input(a.target, MANIFEST["target"]["sha256"])
    if a.mode == "khan":
        if a.khan_dir is None:
            p.error("--khan-dir is required")
        khan = [verify_input(a.khan_dir / f"Khan_{k}.csv", MANIFEST["khan"]["git_blobs"][k], True)
                for k in ("xtrain", "xtest", "ytrain", "ytest")]
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    report = {"mode": a.mode, "python": platform.python_version(), "commit": git.stdout.strip() if git.returncode == 0 else None,
              "packages": {k: importlib.metadata.version(k) for k in ("numpy", "scipy", "pandas", "scikit-learn")},
              "status": "failed"}
    try:
        if a.mode == "core":
            commands = [
                ("unittest", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"]),
                ("rank_audit", [sys.executable, RESEARCH / "rank_completion/test_audit.py"]),
                ("unequal", [sys.executable, RESEARCH / "shared_shift/test_unequal.py"]),
                ("cutoff", [sys.executable, RESEARCH / "shared_shift/test_cutoff_status.py"]),
                ("model_algebra", [sys.executable, RESEARCH / "base_study/washout_gate.py", "--self-test"]),
            ]
            for name, command in commands:
                run(out, name, command)
            report["detail"] = "data-independent regression and historical inference tests passed"
        elif a.mode == "source":
            report["detail"] = source_checks(out, source)
        elif a.mode == "target":
            report["detail"] = target_checks(out, source, target)
        else:
            dest = out / "khan.json"
            report["node"] = subprocess.check_output(["node", "--version"], text=True).strip()
            run(out, "khan", ["node", RESEARCH / "contribution_audit/khan_benchmark.mjs", *khan, dest])
            compare(read_json(dest), read_json(RESEARCH / "contribution_audit/khan_benchmark_results.json"), "Khan")
            report["detail"] = "full archived Khan output matched within numerical tolerance"
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
