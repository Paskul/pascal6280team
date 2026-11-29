"""Write the episodes of A.jsonl that also exist in B.jsonl (same scene and sample seed) to OUT.jsonl, so that pooled
readouts (box_value.py, taxonomy.py, ...) compare arm and control on the same episodes.  usage: common_filter.py A B OUT"""
import json, sys
keys = set()
for l in open(sys.argv[2]):
    r = json.loads(l)
    if 'scene' in r:
        keys.add((r['scene'], r['sample_seed']))
with open(sys.argv[3], 'w') as f:
    for l in open(sys.argv[1]):
        r = json.loads(l)
        if 'scene' in r and (r['scene'], r['sample_seed']) in keys:
            f.write(l)
