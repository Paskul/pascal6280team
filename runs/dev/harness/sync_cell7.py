#!/usr/bin/env python
"""Write a dev agent file into cell 7 of the planning notebook (and nothing else).

usage: sync_cell7.py AGENT.py      -> replaces cell 7's source, keeps the notebook's JSON format
       sync_cell7.py --check A.py  -> exit 0 iff cell 7 already equals A.py
"""
import json
import sys
from pathlib import Path

NB = Path('/home/mrsl/Desktop/Pascal/code/pascalteam-cis6280-final-project/assignment/planning/colab.ipynb')


def to_lines(text):
    text = text.rstrip('\n')
    lines = text.splitlines(keepends=True)
    return lines


def main():
    check = sys.argv[1] == '--check'
    src = Path(sys.argv[-1]).read_text()
    raw = NB.read_text(encoding='utf-8')
    nb = json.loads(raw)
    assert json.dumps(nb, indent=1, ensure_ascii=False)+'\n' == raw, 'notebook format changed; refusing'
    cell = nb['cells'][7]
    assert cell['cell_type'] == 'code' and 'class GoalPlanningAgent' in ''.join(cell['source'])
    same = ''.join(cell['source']) == src.rstrip('\n')
    if check:
        print('cell 7 matches' if same else 'cell 7 differs')
        sys.exit(0 if same else 1)
    before = [''.join(c['source']) for c in nb['cells']]
    cell['source'] = to_lines(src)
    cell['outputs'], cell['execution_count'] = [], None
    after = [''.join(c['source']) for c in nb['cells']]
    changed = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
    assert changed in ([], [7]), changed
    NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')
    print('cell 7 updated' if changed else 'cell 7 unchanged', f'({len(cell["source"])} lines)')


if __name__ == '__main__':
    main()
