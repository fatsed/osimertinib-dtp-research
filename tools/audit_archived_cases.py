"""Recount archived MILE fixed-zero decisions; no model fitting or score solving."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def call(lo, hi):
    return 1 if lo > 0 else -1 if hi <= 0 else 0


def audit(directory):
    totals = {k: dict(n=0, exact=0, box=0, wrong=0, box_wrong=0, flips=0, shared_exact=0) for k in ('controlled', 'pathway')}
    reports = []
    paths = sorted(directory.glob('*-mile-masks-*.zip')) + sorted(directory.glob('*-mile-pathway-*.zip'))
    paths = [p for p in paths if '-plan.zip' not in p.name]
    require(len(paths) == 6, 'expected six case archives')
    seen = set()
    for path in paths:
        kind = 'pathway' if '-mile-pathway-' in path.name else 'controlled'
        with zipfile.ZipFile(path) as z:
            scenarios = json.loads(z.read('scenarios.json'))
            models = {s['model'] for s in scenarios}
            require(len(models) == 1, 'mixed model archive')
            model = models.pop()
            require(model in {'logistic', 'linear_svm', 'nearest_centroid'} and (kind, model) not in seen, 'duplicate or unknown model')
            seen.add((kind, model))
            expected = {(s['family'], int(s['k']), int(s['rep'])): s for s in scenarios}
            require(len(expected) == len(scenarios) == (60 if kind == 'pathway' else 480), 'scenario count')
            groups = defaultdict(lambda: dict(n=0, exact=0, box=0, wrong=0, box_wrong=0, flips=0))
            identifiers = defaultdict(set)
            with gzip.GzipFile(fileobj=z.open('score_cases.csv.gz')) as gz:
                for row in csv.DictReader(io.TextIOWrapper(gz, encoding='utf-8', newline='')):
                    key = (row['family'], int(row['k']), int(row['rep']))
                    require(key in expected, 'unexpected scenario')
                    gsm = row['gsm']
                    require(gsm not in identifiers[key], 'duplicate profile within scenario')
                    identifiers[key].add(gsm)
                    lo, hi, blo, bhi, clean = (int(row[k]) for k in ('lower_numerator', 'upper_numerator', 'box_lower_numerator', 'box_upper_numerator', 'clean_numerator'))
                    require(blo <= lo <= clean <= hi <= bhi, 'score/box containment')
                    label = int(row['label'])
                    require(label in (0, 1), 'invalid label')
                    y = 1 if label else -1
                    a, b = call(lo, hi), call(blo, bhi)
                    require(not b or a == b, 'box call not preserved')
                    g = groups[key]
                    g['n'] += 1
                    g['exact'] += bool(a)
                    g['box'] += bool(b)
                    g['wrong'] += bool(a and a != y)
                    g['box_wrong'] += bool(b and b != y)
                    g['flips'] += bool(a and a != call(clean, clean))
            require(groups.keys() == expected.keys(), 'missing scenarios')
            total = dict.fromkeys(totals[kind], 0)
            for key, g in groups.items():
                s = expected[key]
                require(g['n'] == s['exact']['n'] == s['box']['n'] == 674, 'profile count')
                require((g['exact'], g['box'], g['wrong'], g['box_wrong'], g['flips']) == (s['exact']['accepted'], s['box']['accepted'], s['exact']['wrong'], s['box']['wrong'], s['full_data_flip']), 'archived scenario mismatch')
                for k, v in g.items():
                    total[k] += v
                total['shared_exact'] += s['shared_status'] == 'exact'
            for k, v in total.items():
                totals[kind][k] += v
            reports.append(dict(archive=path.name, model=model, family=kind, **total))
    return dict(status='passed', scope='fixed-zero recount and containment from archived numerators; shared_exact counts stored statuses only, not independently certified', archives=reports, totals=totals)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    report = audit(a.directory)
    with a.out.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(json.dumps(report, indent=2))
