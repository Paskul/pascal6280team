import json, sys, numpy as np
seeds = [int(s) for s in np.load('/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/dataset/goals/scripted-val300-every80/goals.npz')['seeds']][32:100]
def done(f): return {json.loads(l)['scene'] for l in open(f'results/{f}.jsonl') if '"scene"' in l}
ok = all(set(seeds) <= done(f) for f in ['ho_final_A', 'ho_bf16', 'base_plan'])
sys.exit(0 if ok else 1)
