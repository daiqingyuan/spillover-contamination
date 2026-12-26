"""Tests of the corpus selection rule of the from-scratch pretraining control (draft)."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pretrain_scratch_corpus_v01 as m


def block(name, licence='CC BY 4.0', homepage='https://example.org/data', columns=('target',), series=10):
    lines = [f'- config_name: {name}', '  features:', '  - name: id', '    dtype: string', '  - name: timestamp', '    sequence: timestamp[ms]']
    for c in columns:
        lines += [f'  - name: {c}', '    sequence: float64']
    lines += ['  splits:', '  - name: train', f'    num_examples: {series}', '  download_size: 1']
    lines += [f'  license: {licence}'] if licence else []
    lines += [f'  homepage: {homepage}'] if homepage else []
    return '\n'.join(lines)


def card(blocks, patterns):
    cfg = '\n'.join(f'- config_name: {n}\n  data_files:\n  - split: train\n    path: {p}' for n, p in patterns.items())
    return '---\nlicense: other\ndataset_info:\n' + '\n'.join(blocks) + '\nconfigs:\n' + cfg + '\n---\n\n# card\n'


def sib(path, size):
    return dict(rfilename=path, size=size, lfs=dict(sha256='ab' * 32, size=size))


class Selection(unittest.TestCase):
    def setUp(self):
        names = dict(good='good/train-*', single='single/train-*', nolic='nolic/train-*', odd='odd/train-*', big='big/train-*', multi='multi/train-*',
                     wiki_daily='wiki_daily/train-*', pages='pages/train-*', training_corpus_tsmixup_10m='training_corpus/tsmixup_10m/train-*',
                     training_corpus_kernel_synth_1m='training_corpus/kernel_synth_1m/train-*')
        blocks = [block('good'), block('single', licence='MIT', columns=('load_kw',)), block('nolic', licence=None), block('odd', licence='CC BY-NC 4.0'),
                  block('big', licence='MIT'), block('multi', columns=('a', 'b')), block('wiki_daily', licence='CC0'),
                  block('pages', licence='CC0', homepage='https://dumps.wikimedia.org/other/pageviews/readme.html'),
                  block('training_corpus_tsmixup_10m', licence=None, homepage=None), block('training_corpus_kernel_synth_1m', licence=None, homepage=None, series=60)]
        self.card = card(blocks, names)
        siblings = [sib('good/train-00001-of-00002.parquet', 5), sib('good/train-00000-of-00002.parquet', 7), sib('single/train-0.parquet', 3),
                    sib('nolic/train-0.parquet', 1), sib('odd/train-0.parquet', 1), sib('big/train-0.parquet', m.MAX_BYTES), sib('big/train-1.parquet', 1),
                    sib('multi/train-0.parquet', 1), sib('wiki_daily/train-0.parquet', 1), sib('pages/train-0.parquet', 1),
                    sib('training_corpus/tsmixup_10m/train-0.parquet', 1)]
        siblings += [sib(f'training_corpus/kernel_synth_1m/train-{i:05d}-of-00020.parquet', 10 + i) for i in (3, 0, 2, 1)]
        self.api = dict(id=m.REPO, sha=m.REVISION, siblings=siblings)

    def test_selected_and_reasons(self):
        plan = m.select(self.card, self.api)
        self.assertEqual([r['config'] for r in plan['real']], ['good', 'single'])
        self.assertEqual([f['path'] for f in plan['real'][0]['files']], ['good/train-00000-of-00002.parquet', 'good/train-00001-of-00002.parquet'])
        self.assertEqual((plan['real'][0]['bytes'], plan['real'][1]['columns']), (12, ['load_kw']))
        reasons = {e['config']: e['reason'] for e in plan['excluded']}
        self.assertEqual(reasons, {'nolic': 'no licence stated on the card', 'odd': 'licence not in the list: CC BY-NC 4.0', 'big': 'larger than the size limit',
                                   'multi': 'not exactly one value column', 'wiki_daily': 'Wikipedia page views', 'pages': 'Wikipedia page views',
                                   'training_corpus_tsmixup_10m': 'training corpus of the Chronos models',
                                   'training_corpus_kernel_synth_1m': 'training corpus of the Chronos models'})
        self.assertEqual([f['path'][-22:] for f in plan['synthetic']['files']], ['train-00000-of-00020.parquet'[-22:], 'train-00001-of-00020.parquet'[-22:]])
        self.assertEqual(plan['totals'], dict(real_configs=2, real_files=3, real_bytes=15, real_series=20, synthetic_bytes=21))

    def test_size_limit_is_inclusive(self):
        api = dict(self.api, siblings=[s for s in self.api['siblings'] if s['rfilename'] != 'big/train-1.parquet'])
        self.assertIn('big', [r['config'] for r in m.select(self.card, api)['real']])

    def test_refusals(self):
        with self.assertRaises(RuntimeError):
            m.select(self.card, dict(self.api, sha='0' * 40))                      # another revision
        with self.assertRaises(RuntimeError):
            m.select(self.card, dict(self.api, siblings=[s for s in self.api['siblings'] if not s['rfilename'].startswith('single/')]))   # a configuration without files
        unhashed = [dict(s, lfs={}) if s['rfilename'].startswith('good/') else s for s in self.api['siblings']]
        with self.assertRaises(RuntimeError):
            m.select(self.card, dict(self.api, siblings=unhashed))
        with self.assertRaises(RuntimeError):
            m.select(self.card.replace('\nconfigs:\n', '\nconfigs:\n- config_name: ghost\n  data_files:\n  - split: train\n    path: ghost/train-*\n'), self.api)
        with self.assertRaises(RuntimeError):
            m.select(self.card, dict(self.api, siblings=[s for s in self.api['siblings'] if '00001-of-00020' not in s['rfilename'] and '00002' not in s['rfilename'] and '00003' not in s['rfilename']]))

    def test_pinned_inputs_give_the_draft_plan(self):
        plan = m.select(*m.pinned_inputs())
        self.assertEqual(json.loads(m.PLAN.read_text(encoding='utf-8')), plan)
        self.assertNotIn('wiki_daily_100k', [r['config'] for r in plan['real']])
        self.assertTrue(all(r['licence'] in m.ALLOWED_LICENCES and r['bytes'] <= m.MAX_BYTES and len(r['columns']) == 1 for r in plan['real']))


if __name__ == '__main__':
    unittest.main()
