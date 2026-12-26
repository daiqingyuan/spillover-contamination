#!/usr/bin/env python3
"""Independent recomputation of the result of scripts/hubble_ellie_exact_match_posthoc_v01.py (not registered).

Loads the independent recomputation script of the registered analysis unchanged, restricts its constants to the row
ellie with the metric exact_match, and lets it compare its own values with the result file.

Standard library only.   python3 scripts/recompute_hubble_ellie_exact_match_posthoc_v01.py
"""
import importlib.util, json, os, sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
INDEPENDENT = 'scripts/recompute_hubble_table_reanalysis_independent_v01.py'
OUT = 'evidence/hubble_ellie_exact_match_posthoc_v01'


def main():
    os.chdir(ROOT)
    res = json.loads(Path(OUT, 'RESULT.json').read_text(encoding='utf-8'))
    spec = importlib.util.spec_from_file_location('independent_recomputation', INDEPENDENT)
    ind = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ind)
    ind.N, ind.METRIC, ind.PAIR_ROWS, ind.OTHER_FORMAT, ind.PARA = {'ellie': ind.N['ellie']}, {'ellie': res['metric']}, {}, {}, {}
    sys.argv = [INDEPENDENT, '--table', res['table'], '--result', OUT + '/RESULT.json', '--out', OUT + '/RECOMPUTATION.json']
    ind.main()


if __name__ == '__main__':
    main()
