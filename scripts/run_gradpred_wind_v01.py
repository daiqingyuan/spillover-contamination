"""Frozen-gradient predictions for the wind domain: one job per invocation.

Design: protocol/gradpred_domain_prediction_design_v01.json (item wind) and protocol/wind_runs_design_v01.json
(predictions_before_training): the same procedure as for the station domains, before any wind training, reported as a
supplementary, non-blind and non-confirmatory item.
The emulation code is that of the frozen station runner scripts/run_gradpred_domain_v01.py and is called unchanged; its
file is not edited. Its functions read the worlds through the module name D, which there is the station runner. Inside
the block wind_loaders() that name is the wind runner scripts/run_tpami_wind_v01.py, whose loaders have the same
interface (they are copies of the station loaders), and the two job functions add this file's SHA-256 and the label of
the domain to the job record before they run; when the block ends, the frozen module is as it was. Everything else is
the frozen code: sessions and job order, input checks, adapter gates, GPU rule, direct emulation, batch digests, records.
Sessions: fast3_wind (moirai2, timesfm25, chronos2; world_01..world_08), tirex_wind_a (world_01..world_08) and, in the
pilot test mode only, check_wind (first world, four families).
In a job record, runner_sha256 is the frozen station emulation runner (the code that ran), domain_runner_sha256 the wind
runner (the loaders), domain_run_design_sha256 the wind run design, and wind_emulation_runner_sha256 this file.
Usage: python3 run_gradpred_wind_v01.py --session SESSION --list [--worlds DIR]
       python3 run_gradpred_wind_v01.py --session SESSION --check-inputs [--worlds DIR]
       python3 run_gradpred_wind_v01.py --session SESSION --job JOB_ID --out RUN_DIR [--worlds DIR]
--worlds (rehearsal worlds) is accepted only in the pilot test mode (TPAMI_PILOT_TEST=1).
"""
from contextlib import contextmanager
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_gradpred_domain_v01 as G     # the frozen emulation runner; used unchanged
import run_tpami_wind_v01 as W          # the wind world loaders

P = G.P
# What the frozen emulation code uses of its module D; the wind runner must offer all of it.
INTERFACE = ('DOMAINS', 'GROUPS', 'DESIGN_SHA', 'STATE', 'design', 'open_domain', 'world_names', 'group_worlds', 'learning_rate',
             'load_world', 'resolve', 'load_policy')


def stamped(job_function):
    """A frozen job function, with this file and the label of the domain written into the job record before it runs."""
    def run(job, out, report):
        report.update(wind_emulation_runner_sha256=P.file_sha(Path(__file__)), label=W.LABEL)
        return job_function(job, out, report)
    return run


@contextmanager
def wind_loaders():
    """Inside this block the frozen emulation code reads the worlds through the wind runner; afterwards it is restored."""
    P.require(all(hasattr(W, name) for name in INTERFACE), 'The wind runner lacks a name the emulation code uses')
    saved = G.D, G.run_gate, G.run_emulation
    G.D, G.run_gate, G.run_emulation = W, stamped(saved[1]), stamped(saved[2])
    try:
        yield G
    finally:
        G.D, G.run_gate, G.run_emulation = saved


def sessions():
    with wind_loaders():
        return G.sessions()


def job_list(session, worlds_dir=None):
    with wind_loaders():
        return G.job_list(session, worlds_dir)


def check_inputs(session, worlds_dir=None):
    with wind_loaders():
        return G.check_inputs(session, worlds_dir)


def main(argv=None):
    with wind_loaders():
        G.main(argv)


if __name__ == '__main__':
    main()
