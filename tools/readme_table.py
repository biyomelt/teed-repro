"""Writes the results table of README.md from results/summary.csv (between the
results-table markers), so README numbers are never typed by hand."""
import csv
import os
import re

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = {(r['tag'], r['dataset']): r for r in csv.DictReader(open(os.path.join(R, 'results/summary.csv')))}
NAMES = [('canny_s1', 'Canny σ=1 (eşik taramalı)'), ('canny_s2', 'Canny σ=2'), ('sobel_s1', 'Sobel + NMS'),
         ('teed_authors', 'TEED, yazarların ağırlıkları'), ('teed_s0', 'TEED, yeniden eğitim, tohum 0'),
         ('teed_s1', 'TEED, yeniden eğitim, tohum 1'), ('teed_notrace_s0', 'Ablasyon: izleme kaybı yok'),
         ('teed_frac25_s0', "Ablasyon: verinin %25'i"), ('student', 'Damıtılmış 4 katmanlı CNN')]


def f(r, k):
    return f"{float(r[k]):.3f}" if r else '–'


L = ['<!-- results-table:start (tools/readme_table.py tarafından results/summary.csv dosyasından üretildi) -->', '',
     '| Yöntem | UDED ODS | UDED OIS | BIPED-test ODS | BIPED-test OIS |', '|---|---|---|---|---|',
     '| Canny, makale Tablo 2 | 0.742 | 0.743 | – | – |', '| TEED, makale Tablo 2 | 0.828 | 0.842 | – | – |']
for t, n in NAMES:
    u, b = rows.get((t, 'UDED')), rows.get((t, 'BIPED'))
    L.append(f'| {n} | {f(u, "ODS")} | {f(u, "OIS")} | {f(b, "ODS")} | {f(b, "OIS")} |')
L += ['', '<!-- results-table:end -->']
p = os.path.join(R, 'README.md')
s = open(p).read()
s = re.sub(r'<!-- results-table:start.*?<!-- results-table:end -->', '\n'.join(L), s, flags=re.S)
open(p, 'w').write(s)
print('README table updated')
