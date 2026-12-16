"""Ten-task official-seed comparison on the 5090 with paired exact McNemar tests.

    python3 -I compare.py vectors.txt [vectors.txt ...]
Input lines: <host> <tag>__<task>_T<gpu> <100-char 0/1 vector> <n> rc=<rc> [<done mtime>].
Duplicated runs of one (model, task) keep the one that finished first (earliest done mtime, else file order).
"""
import math, sys
rows = {}
for path in sys.argv[1:]:
    for i, l in enumerate(open(path)):
        f = l.split()
        if len(f) < 3 or len(f[2]) != 100: continue
        m, t = f[1].split('__'); t = t.rsplit('_T', 1)[0]
        key = float(f[5]) if len(f) > 5 and f[5].replace('.', '').isdigit() else float(i)
        if (m, t) not in rows or key < rows[(m, t)][0]:
            rows[(m, t)] = (key, f[2], f[0])
d = {k: v[1] for k, v in rows.items()}
M = {'r50_87': 'c2L_r50all_87_85000', 'r50_s2': 'c2L_r50all_s2_85000', 'r50_s3': 'c2L_r50all_s3_85000',
     'v2_s1': 'c2L_r50all_v2mix2_87_85000', 'v2_s2': 'c2L_r50all_v2mix2_s2_87_85000', 'v2_s3': 'c2L_r50all_v2mix2_s3_87_85000',
     'soup3': 'c2L_r50all_v2mix2_soup3_87_85000',
     '95k_a': 'c2L_r50all_v2mix2_95k_87_95000', '95k_b': 'c2L_r50all_v2mix2_95k_s2_87_95000',
     '95k_c': 'c2L_r50all_v2mix2_95k_s3_87_95000', '95k_d': 'c2L_r50all_v2mix2_95k_s4_87_95000',
     'soup2': 'c2L_r50all_v2mix2_95k_soup2_87_95000', 'soup4': 'c2L_r50all_v2mix2_95k_soup4_87_95000'}
TASKS = ['click_bell', 'drawer_open_place', 'handle_basket', 'item_assembly', 'items_handover', 'manipulate_pipette',
         'mixer_operating', 'sample_loading', 'table_rearrangement', 'water_pouring']
full = {k: m for k, m in M.items() if all((m, t) in d for t in TASKS)}
part = {k: [t for t in TASKS if (m, t) in d] for k, m in M.items() if k not in full and any((m, t) in d for t in TASKS)}
def p_exact(b, c):
    n = b + c; k = min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
def pair(a, b, tasks=TASKS):
    B = sum(1 for t in tasks for i in range(100) if d[(a, t)][i] == '1' and d[(b, t)][i] == '0')
    C = sum(1 for t in tasks for i in range(100) if d[(a, t)][i] == '0' and d[(b, t)][i] == '1')
    return B, C, p_exact(B, C)
show = list(full) + list(part)
print(f'{"task":20}' + ''.join(f'{k:>7}' for k in show))
for t in TASKS:
    print(f'{t:20}' + ''.join(f'{d[(M[k], t)].count("1"):>7}' if (M[k], t) in d else f'{"-":>7}' for k in show))
print(f'{"TOTAL (10 tasks)":20}' + ''.join(f'{sum(d[(M[k], t)].count("1") for t in TASKS):>7}' if k in full else f'{"-":>7}' for k in show))
if part:
    print('partial: ' + '; '.join(f'{k} {len(v)}/10' for k, v in part.items()))
new = [k for k in ('95k_a', '95k_b', '95k_c', '95k_d', 'soup2', 'soup4') if k in full]
ref = [k for k in ('v2_s1', 'v2_s2', 'v2_s3', 'soup3') if k in full]
print('\npaired exact McNemar over 10 tasks x 100 seeds (+ row-only successes / - column-only)')
for k in new:
    print(f'{k:6} ' + '  '.join(f'vs {o}: +{b}/-{c} p={p:.3f}' for o in ref for b, c, p in [pair(M[k], M[o])]))
for i, a in enumerate(new):
    for b_ in new[i + 1:]:
        b, c, p = pair(M[a], M[b_]); print(f'{a} vs {b_}: +{b}/-{c} p={p:.3f}')
