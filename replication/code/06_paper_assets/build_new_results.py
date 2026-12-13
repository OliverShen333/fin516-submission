"""Render a new paper tree with no reads of delivered numerical artifacts."""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

PACKAGE = Path(__file__).resolve().parents[2]
SCRIPTS = ['fig_lead_ic','fig_coverage','fig_walkforward','fig_conv','fig_regime','fig_models',
           'fig_monthly_legs','fig_gross','fig_horizon','fig_general','fig_calibration',
           'gen_pkg1_tables','gen_lead_d_table','gen_oos_tables','gen_tables_v4',
           'gen_funding_table','gen_quartile_table','gen_leg_tables','gen_scale_tables']


def build(results, output, protocol, reference_pdf=None):
    sys.path.insert(0,str(PACKAGE))
    from pipeline.writable_copy import copytree_writable,copyfile_writable,remove_empty_tree
    started=time.monotonic();results=Path(results).resolve();output=Path(output).resolve()
    if results == (PACKAGE/'stored_results').resolve():
        raise ValueError('Use --mode stored for the shipped regression inputs')
    if output.exists() and any(output.iterdir()):
        # A retry after the aside step leaves the (read-only) directory skeleton of the failed copy: no files, only directories.
        if not remove_empty_tree(output):raise FileExistsError('Build output must be new or empty')
    output.mkdir(parents=True,exist_ok=True);paper=output/'paper'
    # Copy only manuscript source and bibliography. Tables, figures, ledger and build
    # directories are intentionally excluded at copy time, including frozen CSVs.
    copytree_writable(PACKAGE/'paper',paper,ignore=shutil.ignore_patterns('ledger','tables','figures','build','ledger_ci_macros.tex','__pycache__'))
    for name in ['tables','figures']:(paper/name).mkdir()
    os.environ.update(FIN516_RESULTS_DIR=str(results),FIN516_PAPER_DIR=str(paper),
                      FIN516_WORK_DIR=str(output/'runtime'),MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
    # Caches go under the build output when the caller set none: the package tree and HOME may be read-only.
    os.environ.setdefault('MPLCONFIGDIR',str(output/'runtime/mpl'));os.environ.setdefault('TEXMFVAR',str(output/'runtime/texmf-var'))
    from recompute_ledger import recompute,used_keys,digest
    count=recompute(results,PACKAGE/'ledger_specs.json',paper/'ledger',protocol,paper)
    if (paper/'ledger/ledger_ci_macros.tex').exists():
        copyfile_writable(paper/'ledger/ledger_ci_macros.tex',paper/'ledger_ci_macros.tex')
    with (output/'artifact_build.log').open('w') as log:
        for name in SCRIPTS:
            subprocess.run([sys.executable,str(PACKAGE/'code/06_paper_assets/figures'/f'{name}.py')],stdout=log,stderr=subprocess.STDOUT,check=True)
    tex='\n'.join(p.read_text() for p in paper.rglob('*.tex') if 'ledger' not in p.parts)
    table_includes=set(re.findall(r'\\input\{(tables/[^}]+)\}',tex))
    for target in table_includes:
        if not (paper/(target+'.tex')).is_file():raise FileNotFoundError('Missing generated table: '+target)
    for target in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',tex):
        if not (paper/target).is_file():raise FileNotFoundError('Missing generated figure: '+target)
    ids=set(json.loads((paper/'ledger/source_audit.json').read_text())[i]['id'] for i in range(count))
    if used_keys(paper)-ids:raise ValueError('Generated assets cite unregistered keys')
    orphans=[]
    for fragment in (paper/'tables').glob('*.tex'):
        if 'tables/'+fragment.stem not in table_includes:
            destination=output/'unreferenced_tables'/fragment.name;destination.parent.mkdir(exist_ok=True)
            shutil.move(fragment,destination);orphans.append(fragment.name)
    (output/'asset_inventory.json').write_text(json.dumps(dict(included_tables=sorted(table_includes),unreferenced_generated_tables=sorted(orphans)),indent=2)+'\n')
    with (output/'pdf_build.log').open('w') as log:
        subprocess.run(['bash',str(paper/'build.sh')],stdout=log,stderr=subprocess.STDOUT,check=True)
    final_log=(paper/'build/compile-pass3.log').read_text()
    if re.search(r'Missing (?:number|interval)',final_log):
        raise ValueError('PDF compilation found unresolved number or interval macros')
    from importlib.util import spec_from_file_location,module_from_spec
    audit_spec=spec_from_file_location('audit_manuscript',Path(__file__).with_name('audit_manuscript.py'))
    auditor=module_from_spec(audit_spec);audit_spec.loader.exec_module(auditor)
    literal_rows=auditor.audit(paper,output/'numeric_literal_audit.json')
    manifest=dict(mode='rerun',seconds=time.monotonic()-started,results_dir=str(results),
                  paper_pdf=str(paper/'build/main.pdf'),pdf_sha256=digest(paper/'build/main.pdf'),ledger_keys=count,
                  generated_tables=sorted(p.name for p in (paper/'tables').glob('*.tex')),
                  literal_numeral_lines_for_review=literal_rows)
    if reference_pdf:
        reference_pdf=Path(reference_pdf).resolve();manifest['reference_pdf_sha256']=digest(reference_pdf)
        # Keep comparison separate from generation. This subprocess is the only optional
        # reader of the retained PDF; it never supplies data to a renderer.
        subprocess.run([sys.executable,str(PACKAGE/'compare_paper_build.py'),'--pdf-only',str(reference_pdf),str(paper/'build/main.pdf'),str(output/'pdf_comparison')],check=True)
    (output/'build_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Built PDF:',manifest['paper_pdf'])
