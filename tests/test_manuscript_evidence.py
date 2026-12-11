"""Verify publication table transcription and evidence scopes, not model training."""
import csv
import hashlib
import json
import statistics
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "results/replay/fresh-2026-12-09"
CANDIDATES = ROOT / "results/publication_candidates/2026-12-11-benchmarks"
MILE = ROOT / "research/independent_benchmarks/results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class ManuscriptEvidence(unittest.TestCase):
    def test_frozen_export_checksums(self):
        for directory in (CANDIDATES, CANDIDATES.parent / "2026-12-11"):
            manifest = read(directory / "manifest.json")
            for name, expected in manifest["outputs"].items():
                self.assertEqual(hashlib.sha256((directory / name).read_bytes()).hexdigest(),
                                 expected, name)
            sources = manifest.get("source_sha256", {})
            sources.update({name: value["sha256"] for name, value in manifest.get("inputs", {}).items()})
            for name, expected in sources.items():
                self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(),
                                 expected, name)

    def test_fixed_cutoff_tables(self):
        source = read(REPLAY / "source/solvers.json")["summary"]
        khan = read(REPLAY / "khan/khan.json")["aggregate"]
        table = rows(CANDIDATES / "fixed_cutoff.csv")
        expected = {(d,k,m) for d in ("Osimertinib","Khan") for k in (7,10,20,30)
                    for m in ("Exact","Box")}
        self.assertEqual(len(table), len(expected))
        self.assertEqual({(r["dataset"],int(r["missing"]),r["method"]) for r in table},expected)
        for row in table:
            k, m = int(row["missing"]), row["method"]
            if row["dataset"] == "Osimertinib":
                z = next(x for x in source if x["k"] == k and x["method"] == ("hull" if m=="Exact" else "box"))
                n, accepted, wrong, width = (z["n"],z["accepted"],z["wrong"],z["mean_width"])
            else:
                z = next(x for x in khan if x["k"]==k)
                key = m.lower()
                n, accepted, wrong, width = (z["n"],z[key+"_accepted"],z[key+"_wrong"],z[key+"_width"])
            self.assertEqual((int(row["cases"]),int(row["accepted"]),int(row["wrong"])), (n,accepted,wrong))
            self.assertAlmostEqual(float(row["coverage"]),accepted/n,places=12)
            self.assertAlmostEqual(float(row["mean_score_width"]),width,places=12)

    def test_shared_cutoff_tables(self):
        source = read(REPLAY / "source/shared.json")
        khan = read(REPLAY / "khan/khan.json")["aggregate"]
        table = rows(CANDIDATES / "shared_cutoff.csv")
        expected = {(d,k,m) for d, ks in (("Osimertinib",(0,7,10,20)),("Khan",(7,10,20,30)))
                    for k in ks for m in ("Shared","Independent")}
        self.assertEqual(len(table),len(expected))
        self.assertEqual({(r["dataset"],int(r["missing"]),r["method"]) for r in table},expected)
        sizes = {x["line"]:len(x["eval_samples"]) for x in source["folds"]}
        for row in table:
            k, shared = int(row["missing"]), row["method"]=="Shared"
            if row["dataset"]=="Osimertinib":
                z = [x for x in source["rows"] if x["k"]==k]
                self.assertTrue(all(x["cutoff_status"]=="exact" and x["feasible"] for x in z))
                n,c = len(z),sum(sizes[x["line"]] for x in z)
                key = "exact" if shared else "outer"
                lo,hi = (statistics.mean(x[key][i] for x in z) for i in (0,1))
                accepted,wrong = sum(x["accepted"] for x in z),sum(x["wrong"] for x in z)
            else:
                z = next(x for x in khan if x["k"]==k)
                self.assertEqual(z["cohorts"],z["feasible"])
                self.assertEqual(z["cohorts"],z["gap_pass"])
                n,c = z["cohorts"],z["shared_eval_n"]
                key = "shared" if shared else "ind"
                lo,hi = z[key+"_lo"],z[key+"_hi"]
                accepted,wrong = z["shared_accepted"],z["shared_wrong"]
            self.assertEqual((int(row["cohorts"]),int(row["evaluation_cases"])),(n,c))
            for name,value in (("mean_lower",lo),("mean_upper",hi),("mean_width",hi-lo)):
                self.assertAlmostEqual(float(row[name]),value,places=12)
            if shared:
                self.assertEqual((int(row["invariant_accepted"]),int(row["invariant_wrong"])),(accepted,wrong))
            else:
                self.assertEqual((row["invariant_accepted"],row["invariant_wrong"]),("",""))

    def test_mile_denominator_and_reference_scopes(self):
        historical = read(ROOT / "docs/archived_evidence_verification_2026-12-10.json")["combined"]
        evaluation = read(MILE / "mile_evaluation_only_audit_2026-12-10.json")
        c = evaluation["counts"]
        sensitivity = read(MILE / "mile_reference_sensitivity_2026-12-10.json")
        self.assertEqual(c["n"],672*c["scenarios"])
        self.assertEqual(historical["n"]-c["n"],2*c["scenarios"])
        self.assertEqual(c["exact"]-c["box"],c["extra"])
        self.assertEqual(historical["wrong"],c["exact_wrong"])
        self.assertEqual(historical["box_wrong"],c["box_wrong"])
        self.assertEqual(c["n"],evaluation["profile_gain"]["n"]*c["scenarios"])
        self.assertAlmostEqual(c["extra"]/c["n"],evaluation["profile_gain"]["mean"],places=12)
        self.assertAlmostEqual(c["shared_accepted"]/c["n"],evaluation["shared_coverage"]["mean"],places=12)
        holdout = sum(sensitivity["holdout"].values())
        self.assertEqual(holdout,640)
        self.assertEqual(sum(x["trials"] for x in sensitivity["results"]),sensitivity["reference_config_scenarios"])
        self.assertEqual(sum(x["evaluation_cases"] for x in sensitivity["results"]),sensitivity["case_config_evaluations"])
        for row in sensitivity["results"]:
            self.assertEqual(row["evaluation_cases"],holdout*row["trials"])
            self.assertAlmostEqual(row["coverage"],row["accepted"]/row["evaluation_cases"],places=12)
            self.assertLessEqual(row["mean_ba_width"],row["mean_independent_ba_width"]+1e-12)


if __name__ == "__main__":
    unittest.main()
