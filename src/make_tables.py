"""Builds every table, figure and number of the report from results/ (no number is
typed by hand). Outputs:
  results/summary.csv         all metrics
  report/numbers.tex          \\newcommand macros used in the report text
  report/tables/*.tex         LaTeX tables
  report/figs/*.pdf|png       figures
"""
import csv
import glob
import json
import os
import re

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .data import list_test_pairs
from .evaluate import edges_nms

MET = 'results/metrics'
MAPS = 'outputs/maps'
CK = 'checkpoints/runs'
TAB = 'report/tables'
FIG = 'report/figs'

# Values copied from the paper (Soria et al., ICCVW 2023, arXiv:2308.06468v1, Table 2:
# trained on BIPED, evaluated on UDED). These are the claim, not our results.
PAPER = {'canny': dict(ODS=0.742, OIS=0.743), 'teed': dict(ODS=0.828, OIS=0.842),
         'teed_train_min': 30, 'teed_epochs': 6, 'teed_params': '58K'}

NAMES = {
    'canny_s1': r'Canny ($\sigma{=}1$)', 'canny_s2': r'Canny ($\sigma{=}2$)',
    'sobel_s1': r'Sobel + NMS ($\sigma{=}1$)',
    'teed_authors': 'TEED, yazarların ağırlıkları',
    'teed_s0': 'TEED, yeniden eğitim (tohum 0)', 'teed_s1': 'TEED, yeniden eğitim (tohum 1)',
    'teed_notrace_s0': 'TEED, izleme kaybı yok', 'teed_frac25_s0': r'TEED, verinin \%25\textquotesingle i',
    'student': 'Damıtılmış 4 katmanlı CNN',
}


def load(tag, ds):
    p = os.path.join(MET, f'{tag}_{ds}.json')
    return json.load(open(p)) if os.path.isfile(p) else None


def macro_name(*parts):
    words = {'0': 'zero', '1': 'one', '2': 'two', '5': 'five', '10': 'ten', '25': 'twentyfive'}
    s = '_'.join(parts)
    s = re.sub(r'\d+', lambda m: words.get(m.group(0), 'n' + 'x' * len(m.group(0))), s)
    return ''.join(w.capitalize() for w in re.split(r'[^A-Za-z]+', s) if w)


def f3(x):
    return '--' if x is None else f'{x:.3f}'


def main():
    os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    macros = {}
    rows = []
    for p in sorted(glob.glob(os.path.join(MET, '*.json'))):
        d = json.load(open(p))
        tag, ds = d['tag'], d['dataset']
        rows.append(dict(tag=tag, dataset=ds, ODS=d['ODS'], OIS=d['OIS'], AP=d['AP'],
                         ODS_T=d['ODS_T'], eval_s=d['eval_seconds']))
        for k in ['ODS', 'OIS', 'AP']:
            macros[macro_name(ds, tag, k)] = f3(d[k])
        macros[macro_name(ds, tag, 'maxrec')] = f3(max(d['pr_curve']['R']))
        macros[macro_name(ds, tag, 'odsr')] = f3(d['ODS_R'])
        macros[macro_name(ds, tag, 'odsp')] = f3(d['ODS_P'])
    with open('results/summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['tag', 'dataset', 'ODS', 'OIS', 'AP', 'ODS_T', 'eval_s'])
        w.writeheader(); w.writerows(rows)

    ta, cs = load('teed_authors', 'UDED'), load('canny_s1', 'UDED')
    if ta and cs:
        macros['CannyGapOds'] = f3(ta['ODS'] - cs['ODS'])
    if ta:
        macros['TeedAuthorsGapOds'] = f'{ta["ODS"] - PAPER["teed"]["ODS"]:+.3f}'.replace('-0.000', '0.000')
        macros['TeedAuthorsGapOis'] = f'{ta["OIS"] - PAPER["teed"]["OIS"]:+.3f}'.replace('-0.000', '0.000')
    # seed mean / spread of the retrained model
    for ds in ['UDED', 'BIPED']:
        rs = [load(t, ds) for t in ['teed_s0', 'teed_s1']]
        rs = [r for r in rs if r]
        if len(rs) == 2:
            for k in ['ODS', 'OIS', 'AP']:
                v = [r[k] for r in rs]
                macros[macro_name(ds, 'teedmean', k)] = f3(np.mean(v))
                macros[macro_name(ds, 'teedhalfrange', k)] = f3(abs(v[0] - v[1]) / 2)

    # ---------------------------------------------------------- Table: claim ----
    L = [r'\begin{tabular}{lccccc}', r'\toprule',
         r'Yöntem & ODS & OIS & AP & $\Delta$ODS & $\Delta$OIS \\', r'\midrule',
         rf'Canny (makale, Tablo 2) & {PAPER["canny"]["ODS"]:.3f} & {PAPER["canny"]["OIS"]:.3f} & -- & & \\']
    for t in ['canny_s1', 'canny_s2', 'sobel_s1']:
        r = load(t, 'UDED')
        if r:
            L.append(rf'{NAMES[t]} & {f3(r["ODS"])} & {f3(r["OIS"])} & {f3(r["AP"])} & '
                     rf'{r["ODS"] - PAPER["canny"]["ODS"]:+.3f} & {r["OIS"] - PAPER["canny"]["OIS"]:+.3f} \\')
    c = load('canny_s1', 'UDED')
    if c:   # one fixed Canny setting (H=100, a common default): binary map, so ODS = OIS
        T, R, P = (np.array(c['pr_curve'][k]) for k in ['T', 'R', 'P'])
        F = 2 * P[19] * R[19] / max(1e-9, P[19] + R[19])
        macros['UdedCannyFixedF'] = f3(F)
        for kk, nm in [(9, 'UdedCannyFixedFlow'), (29, 'UdedCannyFixedFhigh')]:   # H=50, H=150
            macros[nm] = f3(2 * P[kk] * R[kk] / max(1e-9, P[kk] + R[kk]))
        L.append(r'Canny ($\sigma{=}1$, sabit $H{=}100$, taramasız)' + rf' & {F:.3f} & {F:.3f} & -- & '
                 rf'{F - PAPER["canny"]["ODS"]:+.3f} & {F - PAPER["canny"]["OIS"]:+.3f} \\')
    L += [r'\midrule',
          rf'TEED (makale, Tablo 2) & {PAPER["teed"]["ODS"]:.3f} & {PAPER["teed"]["OIS"]:.3f} & -- & & \\']
    for t in ['teed_authors', 'teed_s0', 'teed_s1']:
        r = load(t, 'UDED')
        if r:
            L.append(rf'{NAMES[t]} & {f3(r["ODS"])} & {f3(r["OIS"])} & {f3(r["AP"])} & ' +
                     (rf'{r["ODS"] - PAPER["teed"]["ODS"]:+.3f} & {r["OIS"] - PAPER["teed"]["OIS"]:+.3f} \\').replace('-0.000', '0.000'))
    L += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(TAB, 'claim_uded.tex'), 'w').write('\n'.join(L))

    # ---------------------------------------------------------- Table: BIPED ----
    L = [r'\begin{tabular}{lccc}', r'\toprule', r'Yöntem & ODS & OIS & AP \\', r'\midrule']
    for t in ['canny_s1', 'canny_s2', 'sobel_s1', 'teed_authors', 'teed_s0', 'teed_s1']:
        r = load(t, 'BIPED')
        if r:
            L.append(rf'{NAMES[t]} & {f3(r["ODS"])} & {f3(r["OIS"])} & {f3(r["AP"])} \\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(TAB, 'biped_test.tex'), 'w').write('\n'.join(L))

    # ------------------------------------------------------- Table: ablation ----
    L = [r'\begin{tabular}{lcccc}', r'\toprule',
         r' & \multicolumn{2}{c}{UDED} & \multicolumn{2}{c}{BIPED-test} \\',
         r'Eğitim ayarı & ODS & OIS & ODS & OIS \\', r'\midrule']
    base = {ds: load('teed_s0', ds) for ds in ['UDED', 'BIPED']}
    for t in ['teed_s0', 'teed_notrace_s0', 'teed_frac25_s0']:
        u, b = load(t, 'UDED'), load(t, 'BIPED')
        if not u:
            continue
        cells = []
        for r, ds in [(u, 'UDED'), (b, 'BIPED')]:
            for k in ['ODS', 'OIS']:
                if r is None:
                    cells.append('--'); continue
                if t != 'teed_s0' and base[ds]:
                    cells.append(f'{r[k]:.3f} ({r[k] - base[ds][k]:+.3f})')
                    macros[macro_name(ds, t, 'delta', k)] = f'{r[k] - base[ds][k]:+.3f}'
                else:
                    cells.append(f'{r[k]:.3f}')
        L.append(NAMES[t] + ' & ' + ' & '.join(cells) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(TAB, 'ablation.tex'), 'w').write('\n'.join(L))

    # -------------------------------------------------------- Table: distill ----
    L = [r'\begin{tabular}{lccc}', r'\toprule',
         r'Model (karşılaştırılan referans) & ODS & OIS & AP \\', r'\midrule']
    for ds in ['UDED', 'BIPED']:
        c = load('canny_s1', ds)
        if c:  # teacher setting H=100 -> k=20 -> threshold index 19 of the sweep
            T, R, P = (np.array(c['pr_curve'][k]) for k in ['T', 'R', 'P'])
            k = 19
            F = 2 * P[k] * R[k] / max(1e-9, P[k] + R[k])
            macros[macro_name(ds, 'teacher', 'F')] = f3(F)
            L.append(rf'{ds}: Canny öğretmen, sabit $H{{=}}100$ (GT) & \multicolumn{{3}}{{c}}{{F = {F:.3f}}} \\')
        s = load('student', ds)
        if s:
            L.append(rf'{ds}: öğrenci CNN (GT) & {f3(s["ODS"])} & {f3(s["OIS"])} & {f3(s["AP"])} \\')
        a = load('student_vs_teacher', ds)
        if a:
            L.append(rf'{ds}: öğrenci CNN (Canny öğretmen) & {f3(a["ODS"])} & {f3(a["OIS"])} & {f3(a["AP"])} \\')
        L.append(r'\midrule')
    L[-1] = r'\bottomrule'
    L.append(r'\end{tabular}')
    open(os.path.join(TAB, 'distill.tex'), 'w').write('\n'.join(L))

    # ---------------------------------------------------------- Table: noise ----
    L = [r'\begin{tabular}{lccc}', r'\toprule',
         r'Yöntem (UDED, ODS) & $\sigma_n{=}0$ & $\sigma_n{=}10$ & $\sigma_n{=}25$ \\', r'\midrule']
    noise_series = {}
    for t in ['canny_s1', 'canny_s2', 'teed_authors', 'teed_s0', 'student']:
        vals = [load(t, 'UDED')] + [load(f'{t}_n{s}', 'UDED') for s in [10, 25]]
        if all(v is None for v in vals[1:]):
            continue
        noise_series[t] = [v['ODS'] if v else np.nan for v in vals]
        L.append(NAMES[t] + ' & ' + ' & '.join(f3(v['ODS'] if v else None) for v in vals) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(os.path.join(TAB, 'noise.tex'), 'w').write('\n'.join(L))

    # --------------------------------------------------------- Table: timing ----
    L = [r'\begin{tabular}{lrrr}', r'\toprule',
         r'Deney & Eğitim (dk) & İterasyon & Parametre \\', r'\midrule']
    total = 0.0
    gpu = None
    for t in ['_speedtest', 'teed_s0', 'teed_s1', 'teed_notrace_s0', 'teed_frac25_s0', 'distill_canny']:
        p = os.path.join(CK, t, 'train_log.json')
        if not os.path.isfile(p):
            continue
        lg = json.load(open(p))
        mins = lg['train_minutes']; total += mins
        gpu = gpu or lg.get('gpu')
        iters = sum(e['iters'] for e in lg['epochs']) if 'epochs' in lg else lg['config']['iters']
        name = {'_speedtest': 'Hız ölçümü', 'distill_canny': 'Canny damıtma'}.get(t, NAMES.get(t, t))
        npar = f'{lg["n_params"]:,}'.replace(',', '{,}')
        L.append(rf'{name} & {mins:.1f} & {iters} & {npar} \\')
        macros[macro_name('train', t, 'min')] = f'{mins:.1f}'
        macros[macro_name('params', t)] = f'{lg["n_params"]:,}'.replace(',', '{,}')
    L += [r'\midrule', rf'Toplam & {total:.1f} & & \\', r'\bottomrule', r'\end{tabular}']
    open(os.path.join(TAB, 'timing.tex'), 'w').write('\n'.join(L))
    macros['TrainTotalMin'] = f'{total:.1f}'
    from .models import count_parameters
    from .teed_ref.ted import TED
    macros['ParamsTeed'] = f'{count_parameters(TED()):,}'.replace(',', '{,}')
    macros['GpuName'] = (gpu or 'CPU').replace('_', ' ')
    if os.path.isfile('results/schedule.json'):
        sc = json.load(open('results/schedule.json'))
        macros['ItersPerEpoch'] = str(sc['iters_per_epoch'])
        macros['ScheduleShare'] = f"{100 * sc['iters_per_epoch'] / 7200:.0f}"
    if os.path.isfile('results/env.json'):
        env = json.load(open('results/env.json'))
        macros['TorchVersion'] = env['torch'].split('+')[0]
        macros['OpencvVersion'] = env['opencv']

    with open('report/numbers.tex', 'w') as f:
        f.write('% generated by src/make_tables.py from results/ -- do not edit\n')
        for k, v in sorted(macros.items()):
            f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')

    figures(noise_series)
    print(f'[tables] {len(rows)} metric files, {len(macros)} macros')


# ------------------------------------------------------------------ figures ----
def figures(noise_series):
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    # PR curves on UDED
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    for t, c in [('canny_s1', '#888888'), ('sobel_s1', '#bbbbbb'), ('teed_authors', '#1f4e79'),
                 ('teed_s0', '#d1495b'), ('student', '#edae49')]:
        r = load(t, 'UDED')
        if not r:
            continue
        R, P = np.array(r['pr_curve']['R']), np.array(r['pr_curve']['P'])
        ok = (R > 0) | (P > 0)
        lbl = re.sub(r'\$|\\sigma\{=\}|\{|\}|\\textquotesingle|\\', '', NAMES[t]).replace('sigma', 'σ')
        ax.plot(R[ok], P[ok], color=c, lw=1.4, label=f"{lbl} [{r['ODS']:.3f}]")
    F = np.linspace(0.1, 0.9, 9)
    rr = np.linspace(0.01, 1, 200)
    for f in F:
        pp = f * rr / (2 * rr - f); m = (pp > 0) & (pp <= 1)
        ax.plot(rr[m], pp[m], color='#eeeeee', lw=0.6, zorder=0)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel('Duyarlılık (recall)'); ax.set_ylabel('Kesinlik (precision)')
    ax.legend(fontsize=6, loc='lower left', frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'pr_uded.pdf')); plt.close(fig)

    # qualitative grid (UDED)
    pairs = list_test_pairs('UDED')
    pick = [p for p in pairs if any(k in p[1] for k in ['06-elephant', '16-tire', '18-img_5935'])][:3] \
        or pairs[:3]
    cols = [('Görüntü', None), ('GT', None), ('Canny σ=1', 'canny_s1'), ('Sobel+NMS', 'sobel_s1'),
            ('TEED (yazarlar)', 'teed_authors'), ('TEED (bizim)', 'teed_s0'), ('Damıtılmış CNN', 'student')]
    cols = [c for c in cols if c[1] is None or os.path.isdir(f'{MAPS}/{c[1]}/UDED')]
    fig, axes = plt.subplots(len(pick), len(cols), figsize=(1.0 * len(cols), 0.8 * len(pick) + 0.2))
    axes = np.atleast_2d(axes)
    for i, (ip, gp) in enumerate(pick):
        stem = os.path.splitext(os.path.basename(gp))[0]
        for j, (title, tag) in enumerate(cols):
            ax = axes[i, j]; ax.axis('off')
            if tag is None:
                im = cv2.imread(ip)[:, :, ::-1] if title == 'Görüntü' else 255 - cv2.imread(gp, 0)
                ax.imshow(im, cmap='gray')
            else:
                r = load(tag, 'UDED')
                m = cv2.imread(f'{MAPS}/{tag}/UDED/{stem}.png', 0).astype(np.float32) / 255
                if tag.startswith('canny'):
                    b = m >= r['ODS_T']
                else:
                    b = edges_nms(m) >= r['ODS_T']
                ax.imshow(~b, cmap='gray')
            if i == 0:
                ax.set_title(title, fontsize=6)
    fig.tight_layout(pad=0.1); fig.savefig(os.path.join(FIG, 'qualitative_uded.png'), dpi=220); plt.close(fig)

    # distillation: where does the student depart from Canny?
    if os.path.isdir(f'{MAPS}/student/UDED') and os.path.isdir(f'{MAPS}/canny_teacher/UDED'):
        sel = [p for p in pairs if any(k in p[1] for k in ['06-elephant', '16-tire', '18-img_5935'])][:3] \
            or pairs[:3]
        fig, axes = plt.subplots(len(sel), 4, figsize=(6.8, 1.45 * len(sel)))
        axes = np.atleast_2d(axes)
        for i, (ip, gp) in enumerate(sel):
            stem = os.path.splitext(os.path.basename(gp))[0]
            t = cv2.imread(f'{MAPS}/canny_teacher/UDED/{stem}.png', 0) > 127
            s = cv2.imread(f'{MAPS}/student/UDED/{stem}.png', 0) > 127      # student at p>=0.5
            diff = np.full(t.shape + (3,), 255, np.uint8)
            diff[t & s] = (60, 60, 60); diff[t & ~s] = (209, 73, 91); diff[~t & s] = (46, 134, 171)
            for j, (im, ti) in enumerate([(cv2.imread(ip)[:, :, ::-1], 'Görüntü'), (~t, 'Canny (öğretmen)'),
                                         (~s, 'Öğrenci CNN (p≥0.5)'), (diff, 'Fark')]):
                axes[i, j].imshow(im, cmap='gray'); axes[i, j].axis('off')
                if i == 0:
                    axes[i, j].set_title(ti, fontsize=7)
        fig.text(0.5, 0.005, 'Fark: gri = ikisinde de, kırmızı = yalnız Canny, mavi = yalnız öğrenci',
                 ha='center', fontsize=6)
        fig.tight_layout(pad=0.2, rect=(0, 0.03, 1, 1))
        fig.savefig(os.path.join(FIG, 'distill_diff.png'), dpi=220); plt.close(fig)

    # noise robustness
    if noise_series:
        fig, ax = plt.subplots(figsize=(3.3, 2.3))
        for t, v in noise_series.items():
            lbl = re.sub(r'\$|\\sigma\{=\}|\{|\}|\\', '', NAMES[t])
            ax.plot([0, 10, 25], v, marker='o', ms=3, lw=1.3, label=lbl)
        ax.set_xlabel('Gauss gürültüsü σ (0–255 ölçeği)'); ax.set_ylabel('UDED ODS')
        ax.legend(fontsize=6, frameon=False); fig.tight_layout()
        fig.savefig(os.path.join(FIG, 'noise_uded.pdf')); plt.close(fig)

    # training curves
    fig, ax = plt.subplots(figsize=(3.3, 2.2)); any_ = False
    for t in ['teed_s0', 'teed_s1', 'teed_notrace_s0', 'teed_frac25_s0']:
        p = os.path.join(CK, t, 'train_log.json')
        if os.path.isfile(p):
            lg = json.load(open(p)); any_ = True
            ax.plot([e['epoch'] + 1 for e in lg['epochs']], [e['mean_loss'] for e in lg['epochs']],
                    marker='o', ms=3, lw=1.2, label=NAMES[t].replace(r'\%25\textquotesingle i', '%25'))
    if any_:
        ax.set_xlabel('Epok'); ax.set_ylabel('Ortalama eğitim kaybı'); ax.legend(fontsize=6, frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(FIG, 'train_loss.pdf'))
    plt.close(fig)


if __name__ == '__main__':
    main()
