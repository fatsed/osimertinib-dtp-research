"""Compare deterministic MILE replay outputs; ignore only declared diagnostics."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

DIAGNOSTICS = {"runtime_seconds", "elapsed_seconds", "seconds",
               "python_heap_single_case_peak_bytes"}

def canonical(obj):
    if isinstance(obj, dict):
        return {k: canonical(v) for k, v in obj.items() if k not in DIAGNOSTICS}
    if isinstance(obj, list):
        return [canonical(v) for v in obj]
    return obj

def digest(path, compressed=False):
    h = hashlib.sha256()
    with (gzip.open(path, "rb") if compressed else path.open("rb")) as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def compare(mode, old, new):
    pairs = {"fit": (["models.json"], []),
             "affine": (["scores.csv"], ["summary.json"]),
             "mask": (["score_cases.csv.gz"], ["scenarios.json", "summary.json"])}
    files, objects = pairs[mode]
    report = {"mode": mode, "byte_or_decompressed_matches": {},
              "deterministic_json_matches": {},
              "excluded_diagnostic_keys": sorted(DIAGNOSTICS)}
    for name in files:
        a, b = (digest(d / name, name.endswith(".gz")) for d in (old, new))
        if a != b:
            raise ValueError(f"{name}: historical {a} != replay {b}")
        report["byte_or_decompressed_matches"][name] = a
    for name in objects:
        a, b = (canonical(json.loads((d / name).read_text())) for d in (old, new))
        if a != b:
            raise ValueError(f"{name}: deterministic JSON differs")
        report["deterministic_json_matches"][name] = True
    report["status"] = "passed"
    return report

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "affine", "mask"])
    p.add_argument("historical", type=Path)
    p.add_argument("replay", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = compare(a.mode, a.historical, a.replay)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report))
