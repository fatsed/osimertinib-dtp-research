"""Metadata-only MILE eligibility audit. Stops before expression matrix rows."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

EXPECTED = {"GSE13159": (2096, "GPL570"), "GSE13164": (1152, "GPL7473")}
LIMIT = 64 * 1024 * 1024


def read_header(stream):
    fields = defaultdict(list)
    digest = hashlib.sha256()
    size = 0
    while True:
        line = stream.readline(LIMIT + 1)
        if not line:
            raise ValueError("matrix start marker not found")
        size += len(line)
        if size > LIMIT:
            raise ValueError("metadata header exceeds resource limit")
        digest.update(line)
        if line.strip() == b"!series_matrix_table_begin":
            break
        if line.startswith(b"!Sample_") or line.startswith(b"!Series_geo_accession"):
            row = next(csv.reader([line.decode("utf-8-sig").rstrip("\r\n")], delimiter="\t"))
            fields[row[0]].append(row[1:])
    return fields, digest.hexdigest(), size


def audit(fields, accession, expected_n, platform):
    def one(key):
        rows = fields.get(key, [])
        if len(rows) != 1:
            raise ValueError(f"expected exactly one {key}")
        return rows[0]
    if one("!Series_geo_accession") != [accession]:
        raise ValueError("unexpected series accession")
    ids = one("!Sample_geo_accession")
    titles = one("!Sample_title")
    platforms = one("!Sample_platform_id")
    if len(ids) != expected_n or len(set(ids)) != expected_n or not all(re.fullmatch(r"GSM\d+", x) for x in ids):
        raise ValueError("unexpected sample count or duplicate/invalid accessions")
    if len(titles) != expected_n or platforms != [platform] * expected_n:
        raise ValueError("unexpected titles/platforms")
    meta = [defaultdict(set) for _ in ids]
    for row in fields.get("!Sample_characteristics_ch1", []):
        if len(row) != expected_n:
            raise ValueError("characteristics length mismatch")
        for i, entry in enumerate(row):
            key, sep, value = entry.partition(":")
            if sep and value.strip():
                meta[i][key.strip().casefold()].add(value.strip())
    keys = sorted(set().union(*(set(m) for m in meta)))
    summaries = {}
    for key in keys:
        values = [m[key] for m in meta]
        single = [next(iter(v)) for v in values if len(v) == 1]
        counts = Counter(single)
        summaries[key] = {
            "nonempty": sum(bool(v) for v in values),
            "conflicting": sum(len(v) > 1 for v in values),
            "distinct_single_values": len(counts),
            "repeated_single_value_groups": sum(n > 1 for n in counts.values()),
        }
        if key in ("leukemia class", "sample type"):
            summaries[key]["counts"] = dict(sorted(counts.items()))
    candidate_keys = [k for k in keys if re.search(r"patient|subject|donor|individual|centre|center|hospital|institution|site|case.?id", k)]
    candidate_fields = [k for k in fields if k.startswith("!Sample_") and re.search(r"patient|subject|donor|individual|centre|center|hospital|institution|site|case.?id", k, re.I)]
    return {"accession": accession, "profiles": len(ids), "platform": platform,
            "distinct_titles": len(set(titles)), "characteristics": summaries,
            "candidate_identity_or_center_keys": candidate_keys,
            "candidate_identity_or_center_fields": candidate_fields,
            "sample_field_names": sorted(k for k in fields if k.startswith("!Sample_")),
            "eligibility": "pending_manual_provenance_review"}, set(ids)


def retrieve(accession):
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE13nnn/{accession}/matrix/{accession}_series_matrix.txt.gz"
    req = urllib.request.Request(url, headers={"User-Agent": "RankCert-metadata-audit/1.0"})
    with urllib.request.urlopen(req, timeout=60) as response, gzip.GzipFile(fileobj=response) as stream:
        fields, sha, size = read_header(stream)
    report, ids = audit(fields, accession, *EXPECTED[accession])
    report.update(url=url, decompressed_header_sha256=sha, decompressed_header_bytes=size)
    return report, ids


def self_test():
    sample = b'!Series_geo_accession\t"GSE0"\n!Sample_geo_accession\t"GSM1"\t"GSM2"\n!Sample_title\t"a"\t"b"\n!Sample_platform_id\t"GPL1"\t"GPL1"\n!Sample_characteristics_ch1\t"leukemia class: A"\t"leukemia class: B"\n!Sample_characteristics_ch1\t"patient id: x"\t"patient id: x"\n!series_matrix_table_begin\nEXPRESSION_NOT_TO_BE_PARSED\n'
    stream = io.BytesIO(sample)
    fields, _, _ = read_header(stream)
    report, ids = audit(fields, "GSE0", 2, "GPL1")
    assert ids == {"GSM1", "GSM2"}
    assert report["characteristics"]["leukemia class"]["counts"] == {"A": 1, "B": 1}
    assert report["characteristics"]["patient id"]["repeated_single_value_groups"] == 1
    assert stream.readline() == b"EXPRESSION_NOT_TO_BE_PARSED\n"
    print("metadata parser self-test passed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if a.out is None:
        p.error("--out required")
    results, ids = [], []
    for accession in EXPECTED:
        report, sample_ids = retrieve(accession)
        results.append(report)
        ids.append(sample_ids)
    output = {"series": results, "cross_stage_gsm_overlap": len(ids[0] & ids[1]),
              "status": "metadata_inventory_only",
              "limitations": ["GSM disjointness does not establish patient independence",
                              "candidate fields require manual semantic verification",
                              "header digest is not a full expression file checksum",
                              "no expression evaluated; no split or model approved"]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
        f.write("\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
