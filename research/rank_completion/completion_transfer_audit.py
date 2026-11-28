"""Retrospective diagnostics, not a new classifier or independent validation.
Positive decision iff score > threshold; abstention uses a separate strict rule.
Intervals must be per-sample feasible extrema for sharpness; box intervals give
outer bounds only. No threshold is selected for deployment from target labels.
"""
import argparse
import json
import math
from pathlib import Path


def audit(rows, threshold=0.0, tolerance=1e-9):
    if not math.isfinite(threshold) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError('invalid threshold/tolerance')
    pos, neg = [], []
    for label, lo, hi in rows:
        if label not in (-1, 1) or not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise ValueError('invalid label or interval')
        (pos if label == 1 else neg).append((lo, hi))
    if not pos or not neg:
        raise ValueError('both classes required')
    def win(p, n):
        return float(p > n) + .5 * float(p == n)
    den = len(pos)*len(neg)
    auc_lo = sum(win(l, h) for l, _ in pos for _, h in neg)/den
    auc_hi = sum(win(h, l) for _, h in pos for l, _ in neg)/den
    p_lo = sum(l > threshold for l, _ in pos)/len(pos)
    p_hi = sum(h > threshold for _, h in pos)/len(pos)
    n_lo = sum(h <= threshold for _, h in neg)/len(neg)
    n_hi = sum(l <= threshold for l, _ in neg)/len(neg)
    # Strict robust threshold gap: perfect forced prediction for ALL completions.
    # The left boundary is inclusive (negative at equality), right exclusive.
    left = max(h for _, h in neg)
    right = min(l for l, _ in pos)
    accepted = [(y, 1 if l > threshold+tolerance else -1 if h < threshold-tolerance else 0)
                for y, l, h in rows]
    n_acc = sum(p != 0 for _, p in accepted)
    wrong = sum(p != 0 and p != y for y, p in accepted)
    return {'n_positive':len(pos), 'n_negative':len(neg), 'threshold':threshold,
            'auc_bounds':[auc_lo,auc_hi], 'ba_bounds':[(p_lo+n_lo)/2,(p_hi+n_hi)/2],
            'positive_recall_bounds':[p_lo,p_hi], 'negative_recall_bounds':[n_lo,n_hi],
            'perfect_threshold_diagnostic':{'left_inclusive':left,'right_exclusive':right,
                'gap':right-left,'nonempty':left<right,'fixed_inside':left<=threshold<right},
            'strict_accepted':n_acc,'strict_wrong':wrong,'strict_abstained':len(rows)-n_acc,
            'strict_coverage':n_acc/len(rows),'strict_selective_error':wrong/n_acc if n_acc else None,
            'strict_positive_correct_coverage':sum(y==1 and p==1 for y,p in accepted)/len(pos),
            'strict_negative_correct_coverage':sum(y==-1 and p==-1 for y,p in accepted)/len(neg)}


def external_report(d):
    if 'target' not in d or 'rows' not in d['target']:
        raise ValueError('external_gate.py output with --target required')
    rows=d['target']['rows']
    if len(rows)!=9 or len({r['gsm'] for r in rows})!=9:
        raise ValueError('expected unique nine-sample transfer cohort')
    if sorted(r['state'] for r in rows)!=['Acute']*3+['Control']*3+['DTP']*3:
        raise ValueError('unexpected states')
    for r in rows:
        if r['label']!=(1 if r['state']=='DTP' else -1):
            raise ValueError('unexpected label')
        if not r['box_lower']<=r['lower']+1e-8 or not r['upper']<=r['box_upper']+1e-8:
            raise ValueError('exact outside box')
    out={}
    for name, cohort in [('DTP_vs_nonDTP',rows),('DTP_vs_Acute',[r for r in rows if r['state']!='Control']),('DTP_vs_Control',[r for r in rows if r['state']!='Acute'])]:
        out[name]={}
        for method, l, h in [('exact','lower','upper'),('box','box_lower','box_upper'),('imputed_point','imputed_score','imputed_score')]:
            out[name][method]=audit([(r['label'],r[l],r[h]) for r in cohort],d['model']['threshold'])
    return {'status':'retrospective_previously_inspected_no_target_threshold_fitting',
            'source_sha256':d['model']['source_sha256'],'target_sha256':d.get('target_sha256'), 'contrasts':out}


def historical_report(d):
    out={}
    for name, case in d['settings_results'].items():
        v=case['variants']['FixedZero']
        rows=[(1 if r['actual']=='DTP' else -1,r['raw_DTP_logit'],r['raw_DTP_logit']) for r in v['predictions']]
        out[name]=audit(rows,v['threshold'])
    return {'status':'historical_point_scores_only_not_rank_completion_or_protected_model', 'contrasts':out}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);p.add_argument('--historical',action='store_true');a=p.parse_args()
    data=json.loads(a.input.read_text()); out=historical_report(data) if a.historical else external_report(data)
    with a.output.open('x') as f: json.dump(out,f,indent=2,allow_nan=False)
    print(json.dumps(out,indent=2,allow_nan=False))
