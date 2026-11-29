#!/usr/bin/env python
"""Bake keyword values into the __init__ defaults of a cell-7 class (cell 8 can't pass new kwargs).

usage: mkcell.py BASE.py OUT.py '{"futures": 3, "futures_k": 4}'
Every key must already be a keyword argument of GoalPlanningAgent.__init__ in BASE.py.
"""
import json
import re
import sys
from pathlib import Path

base, out, cfg = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])
src = base.read_text()
start = src.index('    def __init__(')
end = src.index('):', start) + 2
sig = src[start:end]
for key, value in cfg.items():
    pat = re.compile(rf'(\b{re.escape(key)}=)([^,\)]+)')
    if len(pat.findall(sig)) != 1:
        sys.exit(f'{key!r} is not a keyword of __init__ in {base}')
    sig = pat.sub(lambda m: m.group(1) + repr(value), sig)
out.write_text(src[:start] + sig + src[end:])
print(f'wrote {out}: {cfg}')
