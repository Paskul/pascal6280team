#!/usr/bin/env python
"""Build a cell-7 source for one idea: dev agent class + that idea's settings baked in as defaults.

usage: make_cell7.py AGENT.py '{"tau_set": 0.5, ...}' OUT.py
Cell 8 calls GoalPlanningAgent(POLICY, "cuda", candidates=16, generate=16, execute=1, tau=0.25);
those arguments pass through unchanged, and the idea's knobs are added on top.
"""
import json
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
cfg = json.loads(sys.argv[2])
assert 'class GoalPlanningAgent(LatentPolicyAgent):' in src
src = src.replace('class GoalPlanningAgent(LatentPolicyAgent):', 'class _PlannerImpl(LatentPolicyAgent):', 1)
settings = ''.join(f'\n    {k!r}: {v!r},' for k, v in cfg.items()) + ('\n' if cfg else '')
wrapper = f'''

# Settings of this experiment (everything else is the baseline behaviour).
PLANNER_SETTINGS = {{{settings}}}


class GoalPlanningAgent(_PlannerImpl):
    """Planner used by the evaluation cell; PLANNER_SETTINGS are applied on top of cell 8's arguments."""

    def __init__(self, policy_path, device="cuda", **kwargs):
        super().__init__(policy_path, device, **{{**PLANNER_SETTINGS, **kwargs}})
'''
Path(sys.argv[3]).write_text(src.rstrip('\n') + '\n' + wrapper)
print('wrote', sys.argv[3])
