"""Summary of the official evaluation of final_H (runs/official-val300) next to the official baseline reports,
plus the compute ratio from runs/official-val300-timing.  usage: official_summary.py"""
import glob
import json
import math
from pathlib import Path

import numpy as np

REPO = Path('/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project')
OUT, TIMING = REPO/'runs/official-val300', REPO/'runs/official-val300-timing'
HF = glob.glob('/home/mrsl/.cache/huggingface/hub/models--YongYong--cis6280-stack-world-models-v2/snapshots/*/'
               'eval/planning-val300')[0]
SEEDS = tuple(int(s) for s in __import__("os").environ.get("SEEDS", "0 2 3").split())  # SEEDS="0 2" for a partial dry run
rng = np.random.default_rng(0)


def load_ours():
    reps = {}
    for f in OUT.glob('*.json'):
        r = json.loads(f.read_text())
        reps[r['sample_seed']] = r
    return reps


def load_official(agent):
    return {s: json.load(open(f'{HF}/{agent}.sample{s}.json')) for s in SEEDS}


def table_row(label, eps):
    p = np.array([e['max_placed'] for e in eps], float)
    g = np.mean([e['grasp_steps'] > 0 for e in eps])
    return (f"| {label} | " + ' | '.join(f'{100*(p >= k).mean():.1f}%' for k in range(1, 5)) +
            f" | {100*g:.1f}% | {p.mean():.2f} |")


def by_key(rep_by_seed):
    return {(e['scene_seed'], s): e['max_placed'] for s, r in rep_by_seed.items() for e in r['episodes']}


def boot_ci(scene_vals, n=10000):
    """scene_vals: (scenes, seeds) array; 95% CI of the mean by resampling scenes."""
    k = len(scene_vals)
    idx = rng.integers(0, k, size=(n, k))
    means = scene_vals[idx].mean(axis=(1, 2))
    return np.percentile(means, [2.5, 97.5])


ours = load_ours()
assert sorted(ours) == list(SEEDS), f'reports found for seeds {sorted(ours)}'
for s, r in ours.items():
    assert r['summary']['episodes'] == 300 and r['task'] == dict(target_count=4, horizon=1795, terminate_on_ground=False)
    assert r['seeds'] == [100035, 103240] and r['config'] == dict(candidates=16, generate=16, execute=1, tau=0.25)
nop, base = load_official('one-sample'), load_official('goal-candidates16-tau0.25')
all_ours = [e for s in SEEDS for e in ours[s]['episodes']]

print('## Table (README format)\n')
print('| Selection | ≥1 | ≥2 | ≥3 | 4 | Grasp | Mean boxes |\n|---|---|---|---|---|---|---|')
print(table_row('one sample, no goal (official report)', [e for s in SEEDS for e in nop[s]['episodes']]))
print(table_row('16 samples, subgoals every 80 steps, τ = 0.25 (official report)', [e for s in SEEDS for e in base[s]['episodes']]))
print(table_row('**final_H (ours)**', all_ours))
print('\n## Per seed\n')
print('| Sample seed | ours | ≥1 | ≥2 | ≥3 | 4 | grasp | policy alone | original planner |\n|---|---|---|---|---|---|---|---|---|')
for s in SEEDS:
    p = np.array([e['max_placed'] for e in ours[s]['episodes']], float)
    print(f"| {s} | {p.mean():.2f} | " + ' | '.join(f'{(p >= k).mean():.3f}' for k in range(1, 5)) +
          f" | {ours[s]['summary']['grasped']:.3f} | {nop[s]['summary']['mean_max_placed']:.3f} | "
          f"{base[s]['summary']['mean_max_placed']:.3f} |")

scenes = sorted({e['scene_seed'] for e in all_ours})
O, N, B = by_key(ours), by_key(nop), by_key(base)
mat = lambda D: np.array([[D[(sc, s)] for s in SEEDS] for sc in scenes], float)
Om, Nm, Bm = mat(O), mat(N), mat(B)
p = Om.ravel()
print(f'\n## Precision\n\nours: mean {p.mean():.3f}, SE {p.std(ddof=1)/math.sqrt(len(p)):.3f} (episodes), '
      f'scene-bootstrap 95% CI {boot_ci(Om)[0]:.2f} … {boot_ci(Om)[1]:.2f}')
fresh = Om[:, 1:]
print(f'seeds 2+3 only (never used in development): {fresh.mean():.3f}, CI {boot_ci(fresh)[0]:.2f} … {boot_ci(fresh)[1]:.2f}')
print(f'seed 0 only: {Om[:, 0].mean():.3f}')
for label, M in (('original planner', Bm), ('policy alone', Nm)):
    D = Om - M
    lo, hi = boot_ci(D)
    w, t, l = int((D > 0).sum()), int((D == 0).sum()), int((D < 0).sum())
    print(f'vs {label} (paired by scene and seed, {D.size} pairs): Δ {D.mean():+.3f} ± {D.std(ddof=1)/math.sqrt(D.size):.3f} SE, '
          f'scene-bootstrap 95% CI {lo:+.2f} … {hi:+.2f}, W/T/L {w}/{t}/{l}, ratio {Om.mean()/M.mean():.2f}x')
D0 = Bm - Nm
print(f'(check: official planner vs policy alone Δ {D0.mean():+.3f}, CI {boot_ci(D0)[0]:+.2f} … {boot_ci(D0)[1]:+.2f}; README: +0.14, 0.06–0.22)')

print('\n## Run facts\n')
for s in SEEDS:
    r = ours[s]
    calls = sum(math.ceil(e['steps']/5) for e in r['episodes'])
    print(f"seed {s}: wall {r['wall_s']/60:.1f} min, code {r['code']}, agent sha256 {r['agent_source']['sha256'][:16]}, "
          f"agent_s/call under load {1000*sum(e['agent_s'] for e in r['episodes'])/calls:.0f} ms, "
          f"success (4 boxes, early stop) {r['summary']['success']:.3f}, mean steps {np.mean([e['steps'] for e in r['episodes']]):.0f}")

print('\n## Compute ratio (one worker, same idle GPU, same 3 scenes, seed 0)\n')
per = {}
for label in ('final_H', 'baseline'):
    f = next((TIMING/label).glob('*.json'))
    r = json.loads(f.read_text())
    calls = sum(math.ceil(e['steps']/5) for e in r['episodes'])
    a = sum(e['agent_s'] for e in r['episodes'])
    per[label] = a/calls
    print(f"{label}: {1000*a/calls:.1f} ms per agent.step call ({calls} calls; per episode agent_s "
          f"{[e['agent_s'] for e in r['episodes']]}, max_placed {[e['max_placed'] for e in r['episodes']]}, "
          f"steps {[e['steps'] for e in r['episodes']]}, seconds {[e['seconds'] for e in r['episodes']]})")
print(f"compute ratio (final_H / original planner, time per decision): {per['final_H']/per['baseline']:.2f}")
