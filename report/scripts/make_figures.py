"""Build every figure and the computed numbers of the report from the logged runs.

Run from the repo root:  python report/scripts/make_figures.py
Inputs (all committed):
  runs/official-val300/*.json           official evaluate.py reports (300 val scenes x sample seeds 0, 2, 3)
  runs/official-val300-timing/*/*.json  compute-ratio runs (same 3 scenes, one worker, idle A5000)
  runs/dev/results/*.jsonl              dev-harness episodes (one JSON line per episode)
Outputs: report/figures/*.pdf and report/generated/numbers.tex (LaTeX macros used by main.tex).
Numbers that come from analyses of privileged logs (not re-derivable from these files) are written
here as constants, with the notesForRunning.md section they come from.
"""
import json
import math
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OFF = ROOT / 'runs/official-val300'
TIM = ROOT / 'runs/official-val300-timing'
DEV = ROOT / 'runs/dev/results'
FIG = ROOT / 'report/figures'
GEN = ROOT / 'report/generated'
FIG.mkdir(parents=True, exist_ok=True)
GEN.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'font.family': 'serif',
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
C_POL, C_BASE, C_OURS, C_GREY = '#9aa5b1', '#4878a8', '#c0504d', '#6b6b6b'
W1, W2 = 3.3, 6.9          # one-column and two-column figure widths (inches)

macros = {}


def macro(name, value):
    macros[name] = value


# ---------------------------------------------------------------- official results
def official():
    reports = {}
    for f in sorted(OFF.glob('*h1795*.json')):
        d = json.loads(f.read_text())
        reports[d['sample_seed']] = d
    assert sorted(reports) == [0, 2, 3], sorted(reports)
    eps = {s: [e['max_placed'] for e in r['episodes']] for s, r in reports.items()}
    assert all(len(v) == 300 for v in eps.values())
    allp = [p for s in (0, 2, 3) for p in eps[s]]
    mean = st.mean(allp)
    macro('OursMean', f'{mean:.2f}')
    macro('OursMeanFine', f'{mean:.3f}')
    for s in (0, 2, 3):
        macro(f'OursSeed{"ABC"[[0, 2, 3].index(s)]}', f'{st.mean(eps[s]):.2f}')
    ge = [sum(p >= k for p in allp) / len(allp) for k in (1, 2, 3, 4)]
    for k, v in zip('ABCD', ge):
        macro(f'OursGe{k}', f'{100 * v:.1f}')
    agent_s = [e['agent_s'] for r in reports.values() for e in r['episodes']]
    macro('OursAgentSLoaded', f'{st.mean(agent_s):.0f}')
    macro('OfficialEpisodes', str(len(allp)))
    # sha of the agent source, identical in all three reports
    shas = {r['agent_source']['sha256'] for r in reports.values()}
    assert len(shas) == 1
    macro('AgentSha', next(iter(shas))[:16])

    # distribution figure: P(peak stack = k), baselines from the README's >=k columns
    readme = {'Policy alone': [81.4, 35.7, 8.6, 1.1], 'Baseline planner': [85.2, 41.4, 11.8, 2.4]}
    dist = {}
    for name, g in readme.items():
        g = [100.0] + g + [0.0]
        dist[name] = [g[k] - g[k + 1] for k in range(5)]
    dist['final\\_H (ours)'.replace('\\_', '_')] = [100 * sum(p == k for p in allp) / len(allp) for k in range(5)]
    means = {'Policy alone': 1.27, 'Baseline planner': 1.41, 'final_H (ours)': mean}

    fig, ax = plt.subplots(figsize=(W1, 1.55))
    shades = ['#f2f2f2', '#d9d9d9', '#a6bddb', '#3690c0', '#034e7b']
    names = list(dist)
    for i, n in enumerate(names):
        left = 0
        for k in range(5):
            ax.barh(i, dist[n][k], left=left, color=shades[k], edgecolor='white', linewidth=0.5,
                    label=f'{k}' if i == 0 else None)
            if dist[n][k] > 7:
                ax.text(left + dist[n][k] / 2, i, f'{dist[n][k]:.0f}', ha='center', va='center', fontsize=6,
                        color='white' if k >= 3 else 'black')
            left += dist[n][k]
        ax.text(101.5, i, f'{means[n]:.2f}', va='center', fontsize=7, fontweight='bold')
    ax.text(101.5, len(names) - 0.35, 'mean', fontsize=6, color=C_GREY)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel('% of episodes (900 per row)')
    ax.legend(ncol=5, loc='lower center', bbox_to_anchor=(0.45, 1.0), frameon=False, handlelength=1,
              columnspacing=0.8, title='peak stack height (boxes)', title_fontsize=6.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / 'official_distribution.pdf')
    plt.close(fig)
    return reports


def timing():
    out = {}
    for label in ('baseline', 'final_H'):
        f = next((TIM / label).glob('*.json'))
        d = json.loads(f.read_text())
        e = d['episodes']
        out[label] = dict(ep=st.mean(x['agent_s'] for x in e),
                          call=1000 * sum(x['agent_s'] for x in e) / sum(math.ceil(x['steps'] / 5) for x in e),
                          boxes=[x['max_placed'] for x in e])
    r_ep = out['final_H']['ep'] / out['baseline']['ep']
    macro('BaseAgentSEp', f"{out['baseline']['ep']:.1f}")
    macro('OursAgentSEp', f"{out['final_H']['ep']:.1f}")
    macro('RatioEpisode', f'{r_ep:.2f}')
    macro('BaseMsCall', f"{out['baseline']['call']:.0f}")
    macro('OursMsCall', f"{out['final_H']['call']:.0f}")
    macro('RatioCall', f"{out['final_H']['call'] / out['baseline']['call']:.2f}")
    macro('SpeedupCall', f"{out['baseline']['call'] / out['final_H']['call']:.1f}")
    return out, r_ep


# ---------------------------------------------------------------- dev-harness helpers
def load(name):
    d = {}
    for line in open(DEV / f'{name}.jsonl'):
        if line.strip():
            e = json.loads(line)
            d.setdefault((e['scene'], e['sample_seed']), e['placed'])   # first record per episode
    return d


def paired(a, b):
    A, B = load(a), load(b)
    k = sorted(set(A) & set(B))
    diff = [A[x] - B[x] for x in k]
    return st.mean(diff), st.stdev(diff) / math.sqrt(len(diff)), len(k)


def on(name, keys):
    d = load(name)
    return st.mean(d[k] for k in keys)


# ---------------------------------------------------------------- Experiment A: one change at a time
def experiment_a():
    # Paired effect of each change on fresh episodes, against the cell that preceded it
    # (finalResults.md, Section 6 table and Appendix A; per-run files in runs/dev/results).
    rows = [
        ('$\\tau{=}0.5$ switching (R1)', 0.06, 0.15, 68),
        ('Forward stage jump (R2--3)', 0.070, 0.040, 200),
        ('Stall escape to start pose (R3)', 0.095, 0.035, 200),
        ('Inverse-dynamics penalty (R6)', 0.24, 0.09, 268),
        ('Coherence with previous plan (R6)', 0.24, 0.09, 200),
        ('Stage move (R8)', 1.02, 0.10, 200),
    ]
    noplan = paired('r9_H_noplan_a', 'r8_F_sm_a')
    macro('NoPlanDelta', f'{noplan[0]:+.2f}')
    macro('NoPlanSE', f'{noplan[1]:.2f}')
    macro('NoPlanN', str(noplan[2]))
    sm_screen = paired('r8_F_sm_a', 'r6_E_coh10_s0a')
    macro('SmScreenDelta', f'{sm_screen[0]:+.2f}')
    macro('SmScreenSE', f'{sm_screen[1]:.2f}')
    remove = [('Remove planning ($K{=}1$)', noplan[0], noplan[1], noplan[2])]

    fig, ax = plt.subplots(figsize=(W1, 2.05))
    labels = [r[0] for r in rows] + [r[0] for r in remove]
    y = list(range(len(labels)))
    for i, (lab, d, se, n) in enumerate(rows + remove):
        col = C_OURS if i < len(rows) else C_GREY
        ax.errorbar(d, i, xerr=1.96 * se, fmt='o', color=col, ms=3.5, capsize=2, lw=1)
        ax.text(1.0, i, f'{d:+.2f} (n={n})', va='center', fontsize=6.5, transform=ax.get_yaxis_transform())
    ax.axvline(0, color='black', lw=0.6)
    ax.axhline(len(rows) - 0.5, color=C_GREY, lw=0.5, ls=':')
    ax.set_yticks(y, [l.replace('$\\tau{=}0.5$', r'$\tau{=}0.5$') for l in labels])
    ax.invert_yaxis()
    ax.set_xlim(-1.3, 1.4)
    ax.set_xlabel(r'paired $\Delta$ mean boxes ($\pm$1.96 SE)')
    fig.tight_layout(pad=0.3)
    fig.subplots_adjust(right=0.77)
    fig.savefig(FIG / 'ablation_forest.pdf')
    plt.close(fig)

    # Cumulative ladder on matched episodes (finalResults.md Section 7, recomputed below where possible)
    ladder = [('Policy alone', 0.97), ('Original planner', 1.34), ('+ jump, escape ($C$)', 1.64),
              ('+ inv.\\ penalty ($E$)', 1.88), ('+ coherence ($F$)', 2.14)]
    return rows, noplan


# ---------------------------------------------------------------- Experiment B: score vs compute
def experiment_b(timing_out, r_ep):
    # (a) candidates per decision K, paired on the same episodes.
    #   Round-4 cell 7 (tau 0.5, bf16, stage jump, escape): 32 matched episodes, val idx 132-163, seed 0.
    k4, k8 = load('s5_c7_n4'), load('s5_c7_n8')
    keys = sorted(set(k4) & set(k8) & set(load('r4_ctrl')) & set(load('r2_noplan')))
    r4 = {1: on('r2_noplan', keys), 4: on('s5_c7_n4', keys), 8: on('s5_c7_n8', keys), 16: on('r4_ctrl', keys)}
    se_r4 = {K: st.stdev([load(n)[k] for k in keys]) / math.sqrt(len(keys))
             for K, n in ((1, 'r2_noplan'), (4, 's5_c7_n4'), (8, 's5_c7_n8'), (16, 'r4_ctrl'))}
    #   final_H: K = 1 (policy's own sample, scripted moves kept) vs 16, 50 matched episodes.
    hk = sorted(set(load('r9_H_noplan_a')) & set(load('r8_F_sm_a')))
    fh = {1: on('r9_H_noplan_a', hk), 16: on('r8_F_sm_a', hk)}
    se_fh = {K: st.stdev([load(n)[k] for k in hk]) / math.sqrt(len(hk))
             for K, n in ((1, 'r9_H_noplan_a'), (16, 'r8_F_sm_a'))}
    macro('SweepN', str(len(keys)))
    macro('FHSweepN', str(len(hk)))
    for K, v in r4.items():
        macro(f'SweepK{"ABCD"[[1, 4, 8, 16].index(K)]}', f'{v:.2f}')
    macro('FHKOne', f'{fh[1]:.2f}')
    macro('FHKSixteen', f'{fh[16]:.2f}')

    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.2))
    Ks = [1, 4, 8, 16]
    a.errorbar(Ks, [r4[K] for K in Ks], yerr=[se_r4[K] for K in Ks], marker='o', ms=3.5, capsize=2,
               color=C_BASE, lw=1.2, label=f'round-4 cell ({len(keys)} matched episodes)')
    a.errorbar([1, 16], [fh[1], fh[16]], yerr=[se_fh[1], se_fh[16]], marker='s', ms=3.5, capsize=2,
               color=C_OURS, lw=1.0, ls='--', label=f'final_H ({len(hk)} matched episodes)')
    a.set_xscale('log', base=2)
    a.set_xticks(Ks, ['1\n(no WM)', '4', '8', '16'])
    a.set_xlabel('candidates per decision $K$  (policy samples = WM rollouts)')
    a.set_ylabel('mean boxes ($\\pm$1 SE)')
    a.set_ylim(0.6, 3.6)
    a.legend(frameon=False, loc='upper left')
    a.set_title('(a) planning compute within one planner', loc='left')

    # (b) official benchmark: mean boxes against measured agent_s per episode, relative to the baseline
    pts = [('Policy alone', None, 1.27, C_POL), ('Baseline planner', 1.0, 1.41, C_BASE),
           ('final_H', r_ep, float(macros['OursMean']), C_OURS)]
    b.axvspan(3.0, 3.4, color='#eeeeee')
    b.axvline(3.0, color=C_GREY, ls='--', lw=0.8)
    b.text(2.95, 0.75, 'compute limit 3$\\times$', rotation=90, ha='right', va='bottom', fontsize=6.5, color=C_GREY)
    for name, x, y, c in pts:
        if x is None:
            b.axhline(y, color=c, lw=0.8, ls=':')
            b.text(1.6, y - 0.17, 'policy alone (1.27)', ha='left', fontsize=6.5, color=C_GREY)
            continue
        b.plot(x, y, 'o', color=c, ms=5)
        b.annotate(f'{name}\n{y:.2f} boxes, {x:.2f}$\\times$', (x, y), textcoords='offset points',
                   xytext=(8, -4 if name == 'final_H' else 4), fontsize=6.5)
    b.set_xlim(0, 3.4)
    b.set_ylim(0.6, 3.6)
    b.set_xlabel('compute ratio: mean agent_s per episode / baseline')
    b.set_title('(b) official benchmark, 900 episodes', loc='left')
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / 'score_vs_compute.pdf')
    plt.close(fig)
    return r4, fh


# ---------------------------------------------------------------- failure analysis
def failures(reports):
    # (a) release outcome vs the box's offset from the tower top when the hand starts to open
    #     (597 releases onto an existing tower, 250 final_H episodes; privileged logs, used for analysis only;
    #     notesForRunning.md, round 9, "Where final_H loses boxes at the tower").
    bins = ['0–1.5', '1.5–2', '2–3', '3–5', '>5']
    grow = [0.95, 0.86, 0.76, 0.07, 0.10]
    # (b) official run: in which stage do episodes stop?
    allp = [e['max_placed'] for r in reports.values() for e in r['episodes']]
    fails = [e for r in reports.values() for e in r['episodes'] if e['max_placed'] < 4]
    tail = [1795 - (e['stage_steps'][-1] if e['stage_steps'] else 0) for e in fails]
    macro('FailEpisodes', str(len(fails)))
    macro('FailIdleMedian', f'{st.median(tail):.0f}')
    gf = sum(e['ground_falls'] > 0 for r in reports.values() for e in r['episodes'])
    macro('GroundFallPct', f'{100 * gf / len(allp):.1f}')

    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 1.9))
    a.bar(bins, grow, color=[C_OURS if g > 0.5 else C_GREY for g in grow], width=0.65)
    for i, g in enumerate(grow):
        a.text(i, g + 0.02, f'{g:.2f}', ha='center', fontsize=6.5)
    a.set_ylim(0, 1.1)
    a.set_xlabel('box offset from tower top when the hand opens (cm)')
    a.set_ylabel('P(tower grows)')
    a.set_title('(a) release outcome (dev logs, 597 releases)', loc='left')

    # time of the k-th placement across the 900 official episodes
    for k, col in zip(range(4), ['#a6bddb', '#74a9cf', '#2b8cbe', '#034e7b']):
        t = sorted(e['stage_steps'][k] for r in reports.values() for e in r['episodes'] if len(e['stage_steps']) > k)
        b.plot(t, [100 * (i + 1) / len(allp) for i in range(len(t))], color=col, lw=1.3, label=f'box {k + 1}')
    b.set_xlim(0, 1795)
    b.set_ylim(0, 100)
    b.set_xlabel('control step of placement')
    b.set_ylabel('% of episodes')
    b.legend(frameon=False, loc='lower right', ncol=2)
    b.set_title('(b) official run: time of the k-th placement', loc='left')
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / 'failures.pdf')
    plt.close(fig)


if __name__ == '__main__':
    reps = official()
    tout, ratio = timing()
    experiment_a()
    experiment_b(tout, ratio)
    failures(reps)
    with open(GEN / 'numbers.tex', 'w', encoding='utf-8') as f:
        f.write('% generated by report/scripts/make_figures.py -- do not edit\n')
        for k, v in sorted(macros.items()):
            f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
    for k, v in sorted(macros.items()):
        print(f'{k:20s} {v}')
