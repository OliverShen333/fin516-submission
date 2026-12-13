"""Rebuild all paper assets and the PDF from the package inputs."""
from pathlib import Path
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

PACKAGE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', required=True, type=Path, help='New, empty build directory')
parser.add_argument('--mode', choices=['rerun', 'stored'], default='rerun')
parser.add_argument('--results', type=Path, help='Results root produced by this run (required in rerun mode)')
parser.add_argument('--protocol', type=Path, default=Path(os.environ.get('FIN516_PROTOCOL', PACKAGE / 'pipeline/protocol.json')))
parser.add_argument('--reference-pdf', type=Path, help='Optional delivered PDF; its hash and page differences are recorded')
args = parser.parse_args()
if args.mode == 'rerun':
    if args.results is None:
        parser.error('--results is required in rerun mode')
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location('build_new_results', PACKAGE / 'code/06_paper_assets/build_new_results.py')
    builder = module_from_spec(spec); spec.loader.exec_module(builder)
    builder.build(args.results, args.output, args.protocol, args.reference_pdf)
    raise SystemExit(0)
output = args.output.expanduser().resolve()
if output.exists() and any(output.iterdir()):
    parser.error('The output directory must be new or empty.')
output.mkdir(parents=True, exist_ok=True)
started = time.monotonic()
os.environ['FIN516_PAPER_DIR'] = str(output / 'paper')
os.environ.setdefault('FIN516_WORK_DIR', str(output / 'runtime'))
os.environ.setdefault('FIN516_RESULTS_DIR', str(PACKAGE / 'stored_results'))
os.environ['MPLBACKEND'] = 'Agg'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import config
sys.path.insert(0, str(PACKAGE))
from pipeline.writable_copy import copytree_writable

for name in ['reference_paper', 'paper']:
    copytree_writable(PACKAGE / 'paper', output / name)
from rebuild_ledger import regenerate
macro_count = regenerate(output / 'paper')
# Compile the reference from the committed artifacts before regenerating them.
with (output / 'reference_build.log').open('w') as log:
    subprocess.run(['bash', str(output / 'reference_paper/build.sh')], stdout=log, stderr=subprocess.STDOUT, check=True)
scripts = ['fig_lead_ic','fig_coverage','fig_walkforward','fig_conv','fig_regime','fig_models',
           'fig_monthly_legs','fig_gross','fig_horizon','fig_general','fig_calibration',
           'gen_pkg1_tables','gen_lead_d_table','gen_oos_tables','gen_tables_v4',
           'gen_funding_table','gen_quartile_table','gen_leg_tables','gen_scale_tables']
with (output / 'artifact_build.log').open('w') as log:
    for name in scripts:
        print('Generating', name, flush=True)
        subprocess.run([sys.executable, str(PACKAGE / 'code/06_paper_assets/figures' / (name + '.py'))],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
with (output / 'pdf_build.log').open('w') as log:
    subprocess.run(['bash', str(output / 'paper/build.sh')], stdout=log, stderr=subprocess.STDOUT, check=True)
with (output / 'comparison.log').open('w') as log:
    subprocess.run([sys.executable, str(PACKAGE / 'compare_paper_build.py'),
                    str(output / 'reference_paper'), str(output / 'paper'), str(output / 'comparison')],
                   stdout=log, stderr=subprocess.STDOUT, check=True)
d = json.loads((output / 'comparison/comparison.json').read_text())
assert d['pages'][0] == d['pages'][1], d['pages']
assert d['boundary_pages'][0] == d['boundary_pages'][1], d['boundary_pages']
assert not d['text_different_pages'] and not d['table_differences']
assert d['ledger_identical'] and d['tex_source_identical']
assert all(v['same_shape'] and v['changed_pixels'] == 0 for v in [*d['page_pixels'].values(), *d['figures'].values()])
# The two hashes above belong to fresh compilations (PDF metadata differs between builds).
# The delivered PDF is recorded separately so that every document names one shipped hash.
import hashlib
d['shipped_pdf_sha256'] = hashlib.sha256((PACKAGE.parent / 'paper/build/main.pdf').read_bytes()).hexdigest()
(output / 'comparison/comparison.json').write_text(json.dumps(d, indent=2) + '\n')
manifest = dict(seconds=round(time.monotonic()-started, 2), results_dir=str(config.RESULTS_DIR),
                paper_pdf=str(output / 'paper/build/main.pdf'), pages=d['pages'][1], main_end_page=int(d['boundary_pages'][1]),
                tables_identical=True, ledger_identical=True, regenerated_macros=macro_count, text_pixel_differences=0)
(output / 'build_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
print(f"PASS: {manifest['pages']} pages, main text ends on page {manifest['main_end_page']}; "
      'table, ledger, text and pixel differences: 0')
print('PDF:', output / 'paper/build/main.pdf')
print('Elapsed seconds:', manifest['seconds'])
