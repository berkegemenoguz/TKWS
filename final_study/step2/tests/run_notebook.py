#!/usr/bin/env python3
"""Run every code cell of a percent-format notebook source in one namespace, outside Jupyter.

A smoke test for machines without Jupyter; `jupyter nbconvert --execute` on the built notebook does the same.
Lines that start with '%' (IPython magics such as %matplotlib) are skipped; set MPLBACKEND=Agg.

Usage: python3 run_notebook.py ../TKWS_S2_Exploratory.py   (with the environment variables of the notebook)
"""
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'step1' / 'araclar'))
from notebook_yap import cells_from  # noqa: E402

cells = [c for c in cells_from(Path(sys.argv[1]).read_text(encoding='utf-8')) if c['cell_type'] == 'code']
namespace = {'__name__': '__main__'}
start = time.time()
for i, cell in enumerate(cells):
    code = '\n'.join(line for line in ''.join(cell['source']).splitlines() if not line.startswith('%'))
    t0 = time.time()
    print(f'\n######## code cell {i} ({cell["id"]})', flush=True)
    try:
        exec(compile(code, f'<cell {i}>', 'exec'), namespace)
    except Exception:
        traceback.print_exc()
        print(f'######## FAILED in code cell {i} after {time.time() - t0:.0f} s', flush=True)
        sys.exit(1)
    print(f'######## code cell {i} done in {time.time() - t0:.0f} s', flush=True)
print(f'\n######## ALL {len(cells)} CODE CELLS RAN in {(time.time() - start) / 60:.1f} min', flush=True)
