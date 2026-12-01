"""Check report scope and provenance without importing the training stack."""
import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_definitions(filename, names, context):
    tree = ast.parse((ROOT / filename).read_text('utf-8'))
    nodes = [n for n in tree.body if getattr(n, 'name', None) in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, 'exec'), context)
    return context


def transfer_definitions():
    ctx = dict(__name__=__name__, dataclass=dataclass,
               PRETRAINED='pretrained', STRATEGIES=('scratch', 'probe', 'finetune'),
               LR_DEFAULT=1e-3, LR_FINETUNE=1e-4,
               STRATEGY_LABELS={'scratch':'From scratch', 'probe':'Linear probe (frozen)', 'finetune':'Fine-tuning'})
    load_definitions('src/transfer_experiments.py', {'Config', '_grid', 'comparisons', 'run_order'}, ctx)
    ctx['GRID'] = ctx['_grid']()
    ctx['BY_TAG'] = {c.tag:c for c in ctx['GRID']}
    return ctx


class ScopeChecks(unittest.TestCase):
    def test_python_syntax_and_notebooks(self):
        for folder in ('src', 'tests', 'checks'):
            for p in (ROOT/folder).rglob('*.py'):
                ast.parse(p.read_text('utf-8-sig'), filename=str(p))
        for p in (ROOT/'notebooks').glob('*.ipynb'):
            self.assertIn('cells', json.loads(p.read_text('utf-8')))

    def test_transfer_grid_and_comparison_pairs(self):
        ctx = transfer_definitions()
        self.assertEqual(set(ctx['BY_TAG']), {'scratch_f100','probe_f100','finetune_f100'})
        self.assertTrue(all(c.fraction == 1 and c.main for c in ctx['GRID']))
        self.assertEqual(ctx['BY_TAG']['finetune_f100'].lr, 1e-4)
        self.assertEqual(ctx['BY_TAG']['probe_f100'].lr, 1e-3)
        self.assertEqual(ctx['run_order'](list(ctx['BY_TAG'])), ['probe_f100','scratch_f100','finetune_f100'])
        for _, a, b, _ in ctx['comparisons']():
            self.assertIn(a, ctx['BY_TAG'])
            self.assertIn(b, ctx['BY_TAG'])

    def test_final_comparison_keeps_all_twelve_lead_models(self):
        families = [(s,s) for s in ['dense','cnn','rnn','rnnattn','transformer']]
        seeds = (42,43,44)
        rec = {'final':True}
        tx = SimpleNamespace(FRACTIONS=(1.0,), STRATEGIES=('scratch','probe','finetune'),
                             STRATEGY_LABELS={s:s for s in ('scratch','probe','finetune')},
                             pct=lambda f:100, all_runs=lambda *args: {},
                             recs_of=lambda runs, tag, seeds: [rec]*len(seeds))
        lx = SimpleNamespace(FAMILIES=families, SINGLE_LEAD_FAMILIES=[('cnn','cnn')],
                             twelve_lead_finals=lambda *args:{s:rec for s in seeds},
                             find_runs=lambda *args:{(f,s):rec for f,_ in families for s in seeds})
        ctx = dict(SEEDS=seeds, Paths=object, dx=SimpleNamespace(_trivial_record=lambda paths:rec),
                   lx=lx, tx=tx, _alias_log=lambda *args:rec)
        load_definitions('src/comparison.py', {'rows'}, ctx)
        rows = ctx['rows'](None, False)
        self.assertEqual({r['key'] for r in rows},
                         {'trivial','zeroshot','onelead_cnn','scratch_f100','probe_f100','finetune_f100'} |
                         {f'twelve_{f}' for f,_ in families})

    def test_retained_individual_logs_match_manifest(self):
        manifest=json.loads((ROOT/'docs/scope_manifest.json').read_text('utf-8'))
        for name, digest in manifest['retained_log_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT/'results/logs'/name).read_bytes()).hexdigest(), digest, name)
        for name in manifest['removed_logs']:
            self.assertFalse((ROOT/'results/logs'/name).exists(), name)

    def test_reduced_aggregates_have_no_excluded_experiments(self):
        for name in ['transfer_summary','comparison_summary']:
            o=json.loads((ROOT/'results/logs'/f'{name}.json').read_text('utf-8'))
            self.assertFalse(any(re.search(r'f10(?!0)|lr1e[34]|probe_spearman', k) for k in o['scalars']))
            self.assertIn('scope_filter', o)
        o=json.loads((ROOT/'results/logs/comparison_summary.json').read_text('utf-8'))
        self.assertEqual(len(o['rows']), 11)
        self.assertEqual({r['key'] for r in o['rows'] if r['key'].startswith('onelead_')}, {'onelead_cnn'})

    def test_input_files_and_report_macros_exist(self):
        report=ROOT/'report'
        definitions=set(re.findall(r'\\newcommand\{\\(\w+)\}', (report/'numbers.tex').read_text('utf-8')))
        visited=set()
        def visit(p):
            if p in visited: return
            visited.add(p)
            self.assertTrue(p.exists(), str(p))
            text=p.read_text('utf-8')
            used=set(re.findall(r'\\((?:eda|dense|cnn|rnn|transformer|generative|transfer|comparison|leads|zeroshot)[A-Z]\w*)\b', text))
            self.assertFalse(used-definitions, f'{p}: {used-definitions}')
            for path in re.findall(r'\\input\{([^{}]+)\}', text):
                target=report/path
                if target.suffix != '.tex': target=target.with_suffix('.tex')
                visit(target)
        for main in ('oriana_prdl.tex','oriana_mllb.tex','maria_prdl.tex','maria_mllb.tex'):
            visit(report/main)

    def test_summary_sources_exist(self):
        for p in (ROOT/'results/logs').glob('*_summary.json'):
            o=json.loads(p.read_text('utf-8'))
            for run in o.get('source_runs', []):
                self.assertTrue((ROOT/'results/logs'/f'{run}.json').exists(), f'{p.name}: {run}')
            for row in o.get('rows', []):
                for run in row.get('run_ids', []):
                    self.assertTrue((ROOT/'results/logs'/f'{run}.json').exists(), run)


if __name__ == '__main__':
    unittest.main(verbosity=2)
