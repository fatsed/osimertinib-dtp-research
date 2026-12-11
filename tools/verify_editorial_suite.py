"""Read-only verification of the editorial suite and frozen computational paths.

This does not rerun models or certify visual quality. Uses only the standard library.
"""
import argparse
import csv
import hashlib
import json
import math
import struct
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / 'results/publication_candidates/2026-12-11-editorial-suite'
STEMS = ('Fig1_framework', 'Fig2_rank_completion', 'Fig3_shared_threshold',
         'Fig4_matched_benchmarks', 'Fig5_mile_validation', 'FigS1_scalability',
         'FigS2_mask_atlas')
PREFIXES = ('src/', 'tests/', 'research/', 'data/', 'scripts/', 'archive/')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blob(path):
    b = path.read_bytes()
    return hashlib.sha1(b'blob ' + str(len(b)).encode() + b'\0' + b).hexdigest()


def png_metadata(path):
    # Read PNG chunks rather than depending on the plotting environment.
    with path.open('rb') as stream:
        require(stream.read(8) == b'\x89PNG\r\n\x1a\n', f'{path}: PNG signature')
        width = height = dpi = None
        while True:
            header = stream.read(8)
            require(len(header) == 8, f'{path}: missing PNG chunk')
            length, kind = struct.unpack('>I4s', header)
            if kind == b'IHDR':
                require(length == 13, 'Invalid PNG IHDR')
                width, height = struct.unpack('>II', stream.read(8))
                stream.seek(length - 8, 1)
            elif kind == b'pHYs':
                require(length == 9, 'Invalid PNG pHYs')
                x, y, unit = struct.unpack('>IIB', stream.read(9))
                require(unit == 1, 'Unknown PNG resolution unit')
                dpi = (x * .0254, y * .0254)
            else:
                stream.seek(length, 1)
            stream.seek(4, 1)
            if kind == b'IEND':
                break
    require(width and height and dpi, f'{path}: missing dimensions or DPI')
    return (width, height), dpi


def verify_frozen():
    lock = read_json(ROOT / 'tools/editorial_computational_lock.json')
    expected = lock['git_blobs']
    for name, value in expected.items():
        require(blob(ROOT / name) == value, f'Frozen computational file changed: {name}')
    # Include newly tracked files in the protected namespaces; ignore local caches.
    tracked = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    actual = {p for p in tracked if p.startswith(PREFIXES) or
              p == 'pyproject.toml' or (p.startswith('requirements') and p.endswith('.txt') and '/' not in p)}
    require(actual == set(expected), 'Frozen computational path set changed')
    return {'integration_commit': lock['integration_commit'], 'verified_blobs': len(expected)}


def verify_exports():
    manifest = read_json(SUITE / 'manifest.json')
    source_lock = read_json(ROOT / 'tools/editorial_figure_sources.json')
    require(manifest['source_commit'] == source_lock['source_commit'], 'Source commit mismatch')
    require(manifest['source_blobs'] == source_lock['sources'], 'Source blob manifest mismatch')
    require(set(manifest['source_sha256']) == {x['path'] for x in source_lock['sources'].values()}, 'Source path set mismatch')
    for v in source_lock['sources'].values():
        p = ROOT / v['path']
        require(blob(p) == v['blob'], f'Source blob mismatch: {p}')
        require(sha256(p) == manifest['source_sha256'][v['path']], f'Source SHA-256 mismatch: {p}')
    require(sha256(ROOT / 'tools/plot_editorial_suite.py') == manifest['generator_sha256'], 'Generator hash mismatch')
    expected = {f'{s}.{e}' for s in STEMS for e in ('pdf', 'svg', 'png')} | {'overview.png'}
    require(set(manifest['outputs']) == expected, 'Incorrect manifest output set')
    require(set(manifest['checks']) == set(STEMS), 'Incorrect manifest check set')
    actual = {p.name for p in SUITE.iterdir() if p.suffix in ('.pdf', '.svg', '.png')}
    require(actual == expected, 'Unexpected or missing figure export')
    for name, value in manifest['outputs'].items():
        require(sha256(SUITE / name) == value, f'Output hash mismatch: {name}')
    for s in STEMS:
        c = manifest['checks'][s]
        size, dpi = png_metadata(SUITE / f'{s}.png')
        require(list(size) == c['png_px'], f'{s}: PNG dimensions mismatch')
        require(c['width_mm'] == 175 and c['dpi'] == 600, f'{s}: manifest print parameters')
        require(abs(size[0] - 175 / 25.4 * 600) < 2 and
                abs(size[1] - c['height_mm'] / 25.4 * 600) < 2 and
                all(abs(x - 600) < 1 for x in dpi), f'{s}: actual print parameters')
        require((SUITE / f'{s}.pdf').read_bytes().startswith(b'%PDF-'), f'{s}: PDF signature')
        svg = (SUITE / f'{s}.svg').read_text()
        require('<svg' in svg and 'Liberation Sans' in svg, f'{s}: SVG/font declaration')
    return manifest, {'figure_count': len(STEMS), 'figure_files': 21, 'hashed_outputs': len(expected),
                      'locked_sources': len(source_lock['sources']), 'dpi': 600}


def verify_evidence(manifest):
    def load(k):
        return read_json(ROOT / manifest['source_blobs'][k]['path'])

    def rows(k):
        with (ROOT / manifest['source_blobs'][k]['path']).open(newline='') as f:
            return list(csv.DictReader(f))

    fixed, shared = rows('fixed'), rows('shared')
    def index(v):
        result = {(x['dataset'], int(x['missing']), x['method']): x for x in v}
        require(len(result) == len(v), 'Duplicate benchmark keys')
        return result
    fi, si = index(fixed), index(shared)
    require(len(fi) == 16 and len(si) == 16, 'Unexpected benchmark row count')
    for (dataset,k,method), row in fi.items():
        n, a, w = map(int, (row['cases'], row['accepted'], row['wrong']))
        require(0 <= w <= a <= n and n == {'Osimertinib':720,'Khan':2400}[dataset], 'Fixed cohort count')
        require(math.isclose(float(row['coverage']), a/n, abs_tol=1e-12), 'Fixed coverage ratio')
        if method == 'Exact':
            other = fi[dataset,k,'Box']
            require(int(other['cases']) == n and int(other['accepted']) <= a, 'Matched fixed comparison')
    for (dataset,k,method), row in si.items():
        l,u,w = map(float,(row['mean_lower'],row['mean_upper'],row['mean_width']))
        require(0 <= l <= u <= 1 and math.isclose(w,u-l,abs_tol=1e-12), 'BA endpoint geometry')
        if method == 'Shared':
            other = si[dataset,k,'Independent']
            require(row['evaluation_cases']==other['evaluation_cases'] and row['cohorts']==other['cohorts'], 'Matched shared comparison')
            require(l+1e-12 >= float(other['mean_lower']) and u <= float(other['mean_upper'])+1e-12, 'Shared enclosure nesting')
            n,a,w = map(int,(row['evaluation_cases'],row['invariant_accepted'],row['invariant_wrong']))
            require(0 <= w <= a <= n, 'Shared invariant counts')
    m = load('mile')
    c = m['counts']
    require(m['profile_gain']['n']==672 and c['n']==1088640 and c['scenarios']==1620, 'Primary MILE scope')
    require(c['exact']-c['box']==c['extra']==79565 and 0<=c['exact_wrong']<=c['exact']<=c['n'] and
            0<=c['box_wrong']<=c['box']<=c['n'], 'Primary MILE counts')
    require(c['strict_shared_tightening']==1161, 'MILE shared strict count')
    ref = load('reference')
    require(sum(ref['holdout'].values())==640 and ref['reference_config_scenarios']==68040, 'Reference sensitivity scope')
    require({r['reference_size'] for r in ref['results']}=={'original2','1','2','4','8','16','32'}, 'Reference size grid')
    for r in ref['results']:
        require(math.isclose(r['coverage'],r['accepted']/r['evaluation_cases'],abs_tol=1e-12) and
                0<=r['mean_ba_width']<=r['mean_independent_ba_width']<=1, 'Reference sensitivity metrics')
    masked = load('masks')
    rows48 = [v for j in masked['jobs'].values() for v in j.get('result',{}).get('aggregate',[])]
    require(len(rows48)==48 and sum(x['score_cases'] for x in rows48)==970560, 'Historical mask scope')
    require(all(x['score_cases']==674*30 for x in rows48), 'Historical mask denominator')
    for method in ('exact','box'):
        require(sum(x[method]['accepted'] for x in rows48)==masked['totals'][method], 'Historical mask counts')
    platform_path = ROOT / 'research/independent_benchmarks/results/mile_affine_2026-12-10.json'
    require(blob(platform_path)=='d3984048d0179b27d522ab3c430c84505faa3eb0','Platform source blob')
    platform = [r for r in read_json(platform_path)['jobs']['evaluate']['result']['results'] if r['universe']=='source_full']
    require(len(platform)==3 and all(r['mapped_genes']==45 and r['unmapped_genes']==55 and
            r['exact']['accepted']==r['box']['accepted']==r['shared']['metrics']['accepted']==0 and
            r['fixed_ba_bounds']==r['shared']['ba_bounds']==['0','1'] for r in platform), 'Platform stress statement')
    return {'matched_fixed_rows':len(fi), 'matched_shared_rows':len(si), 'primary_mile_profiles':672,
            'primary_mile_repeated_cases':c['n'], 'reference_sensitivity_profiles':640,
            'historical_mask_profiles':674, 'historical_mask_strata':len(rows48),
            'platform_models':len(platform), 'platform_source_sha256':sha256(platform_path)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path)
    args=p.parse_args()
    frozen=verify_frozen()
    manifest,exports=verify_exports()
    evidence=verify_evidence(manifest)
    report={'status':'pass','frozen':frozen,'exports':exports,'evidence':evidence,
            'limitations':['Not a new experiment or independent proof review.',
                           'Does not verify individual plotted artist coordinates or page placement.',
                           'Embedded fonts checked by separate CI pdffonts step.']}
    s=json.dumps(report,indent=2)+'\n'
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(s)
    print(s,end='')


if __name__=='__main__':
    main()
