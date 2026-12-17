#!/usr/bin/env python3
"""Yüzde biçimli .py kaynağından .ipynb üretir ("# %%" kod hücresi, "# %% [markdown]" metin hücresi).

Kullanım: python3 notebook_yap.py TKWS_S1_HeldOut.py TKWS_S1_HeldOut.ipynb
İlk "# %%" satırından önceki satırlar (kaynak notu) notebook'a girmez.
"""
import json
import re
import sys
from pathlib import Path


def cells_from(source):
    cells, cur, kind = [], [], None

    def flush():
        if kind is None:
            return
        lines = cur[:]
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if kind == 'markdown':
            lines = [l[2:] if l.startswith('# ') else l[1:] if l.startswith('#') else l for l in lines]
        cell = {'cell_type': kind, 'id': f'c{len(cells):03d}', 'metadata': {},
                'source': [l + '\n' for l in lines[:-1]] + lines[-1:]}
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    for line in source.splitlines():
        m = re.match(r'^# %%( \[markdown\])?\s*$', line)
        if m:
            flush()
            cur, kind = [], 'markdown' if m.group(1) else 'code'
            continue
        cur.append(line)
    flush()
    return cells


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    nb = {'cells': cells_from(src.read_text(encoding='utf-8')),
          'metadata': {'accelerator': 'GPU', 'colab': {'provenance': [], 'gpuType': 'T4'},
                       'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                       'language_info': {'name': 'python'}},
          'nbformat': 4, 'nbformat_minor': 5}
    dst.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(f'{dst}: {len(nb["cells"])} hücre')


if __name__ == '__main__':
    main()
