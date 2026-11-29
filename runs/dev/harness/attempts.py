"""Shared helper: grasp attempts with outcomes, minus the event labeler's release artifacts.

signals.events() opens a new 'grasp_attempt' when the fingertips still press a box that was just set
down (before it debounces into the structure); that resets the pending release, so the placement event
is lost and the brief attempt ends as 'grasp_failure'. Signature: an attempt on an object whose previous
event was its own lift/regrasp (it was still in hand). Those are dropped here.
"""


def attempts(r):
    ev = r['events']
    last = {}
    out, open_ = [], {}
    for e in ev:
        o = e['object']
        if e['event'] == 'grasp_attempt':
            artifact = last.get(o) in ('lift', 'regrasp')
            open_[o] = (e['step'], artifact)
        elif e['event'] in ('lift', 'regrasp', 'grasp_failure') and o in open_:
            st, art = open_.pop(o)
            out.append(dict(step=st, end=e['step'], obj=o, ok=int(e['event'] != 'grasp_failure'), artifact=art))
        last[o] = e['event']
    return out
