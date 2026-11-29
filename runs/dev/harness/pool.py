#!/usr/bin/env python
"""Pool paired box differences over several (control, arm) result-file pairs.

usage: pool.py REF1.jsonl:ARM1.jsonl [REF2.jsonl:ARM2.jsonl ...] [--boot 20000]
Prints each pair's d +/- SE (W/T/L), then the pooled mean difference over all common episodes with its paired
SE and a bootstrap 95% CI that resamples episodes within each pair (stratified)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from compare3 import load  # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    nboot = int(sys.argv[sys.argv.index('--boot') + 1]) if '--boot' in sys.argv else 20000
    if '--boot' in sys.argv:
        args = [a for a in args if a != str(nboot)]
    diffs = []
    for pair in args:
        ref_path, arm_path = pair.split(':')
        ref, arm = load(ref_path), load(arm_path)
        keys = sorted(set(ref) & set(arm))
        d = np.array([arm[k]['placed'] - ref[k]['placed'] for k in keys], float)
        diffs.append(d)
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan')
        print(f'{Path(ref_path).stem:>18} -> {Path(arm_path).stem:<22} n={len(d):3d}  '
              f'{np.mean([ref[k]["placed"] for k in keys]):.2f} -> {np.mean([arm[k]["placed"] for k in keys]):.2f}  '
              f'd {d.mean():+.3f} +/- {se:.3f}  W/T/L {(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}')
    alld = np.concatenate(diffs)
    se = alld.std(ddof=1) / np.sqrt(len(alld))
    rng = np.random.default_rng(0)
    boot = np.zeros(nboot)
    for d in diffs:
        boot += rng.choice(d, (nboot, len(d))).sum(1)
    boot /= len(alld)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f'{"pooled":>18}    {"":<22} n={len(alld):3d}  d {alld.mean():+.3f} +/- {se:.3f}  '
          f'boot 95% CI {lo:+.3f}..{hi:+.3f}  W/T/L {(alld > 0).sum()}/{(alld == 0).sum()}/{(alld < 0).sum()}')


if __name__ == '__main__':
    main()
