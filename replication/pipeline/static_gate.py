#!/usr/bin/env python3
"""Static portability, DAG, template, and import-closure checks."""
from __future__ import annotations
import argparse
import os
import ast
import json
import re
import subprocess
import sys
import sysconfig
import pkgutil
import importlib.util
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "replication"
BAD = re.compile("/" + "home/|/" + "scratch/|xs" + "3425|btc" + "-backtest", re.I)
STDLIB = set(sys.builtin_module_names)
for _item in pkgutil.iter_modules([sysconfig.get_path("stdlib")]):
    STDLIB.add(_item.name)


def check_graph(errors):
    document=json.loads((P / "pipeline/stages.json").read_text())
    graph=document['stages']
    declared=document['stage_order']
    if len(declared)!=len(set(declared)) or set(declared)!=set(graph):
        errors.append('Stage order must list every stage exactly once')
    positions={name:index for index,name in enumerate(declared)}
    for name,spec in graph.items():
        for dep in spec.get('depends',[]):
            if dep in positions and positions.get(name,-1)<=positions[dep]:
                errors.append(f'Stage order violates dependency: {dep} -> {name}')
    state, order = {}, []
    writers = {}

    def visit(node):
        if state.get(node) == 1:
            errors.append(f"DAG cycle at {node}")
            return
        if state.get(node) == 2:
            return
        if node not in graph:
            errors.append(f"Missing stage dependency: {node}")
            return
        state[node] = 1
        stage = graph[node]
        for dep in stage.get("depends", []):
            visit(dep)
        if node != "init":
          for output in stage.get("parents", []):
            if output in writers:
                errors.append(f"Duplicate output parent writer {output}: {writers[output]} and {node}")
            writers[output] = node
        state[node] = 2
        order.append(node)

    for name in graph:
        visit(name)
    if "E_catalogue" in graph and graph["E_catalogue"].get("tasks") != "singleton":
        errors.append("Catalogue must be one singleton after all feature tasks")
    for name, stage in graph.items():
        if stage.get("tasks") == "array" and not stage.get("task_list"):
            errors.append(f"Array stage {name} has no task list")
    return order


def check_imports(errors):
    modules = {}
    for path in P.rglob("*.py"):
        if "stored_results" in path.parts or "tests" in path.parts:
            continue
        rel = path.relative_to(P).with_suffix("")
        name = ".".join(rel.parts)
        modules[name] = path
    for path in P.rglob("*.py"):
        if "stored_results" in path.parts or "tests" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text())
        except (SyntaxError, UnicodeDecodeError) as exc:
            errors.append(f"Syntax/unreadable {path.relative_to(ROOT)}: {exc}")
            continue
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Import):
                targets.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                targets.append(node.module)
            for target in targets:
                if target in modules:
                    continue
                # A copied top-level compatibility import can resolve to one staged module.
                if target.split(".")[-1] in {key.rsplit(".", 1)[-1] for key in modules}:
                    continue
                top = target.split(".", 1)[0]
                if top not in STDLIB and importlib.util.find_spec(top) is None and not any(top == x for x in
                        ("numpy", "pandas", "scipy", "sklearn", "matplotlib", "pyarrow",
                         "PIL", "requests", "numba", "torch", "joblib", "threadpoolctl")):
                    errors.append(f"Unresolved import {target} in {path.relative_to(ROOT)}")
        # Numerical helpers must be shipped modules, not extracted source strings.
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "exec":
                if path.is_relative_to(P / 'code'):
                    errors.append(f"Runtime source execution in {path.relative_to(ROOT)}")
    mapping=json.loads((P/'source_map.json').read_text())
    for original,copied in mapping.items():
        if not (P/copied).exists():
            errors.append(f"Missing source-map target {original}: {copied}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sbatch", action="store_true")
    args = ap.parse_args()
    errors = []
    subprocess.run([sys.executable, '-B', str(P / 'tests/frozen_sources_and_resume/test_frozen_sources.py')], check=True)
    check_graph(errors)
    from result_contracts import check as check_results
    check_results(errors)
    check_imports(errors)
    import path_preflight
    errors.extend(path_preflight.static_checks(P))
    import baseline_isolation
    errors.extend(baseline_isolation.check(P))
    import import_resolution
    errors.extend(import_resolution.static_errors(P))
    templates = sorted((P / "slurm").glob("*.sbatch"))
    for name in ('sbatch', 'squeue', 'sacct', 'scancel', 'scontrol', 'sinfo'):
        path = P / 'local_scheduler/bin' / name
        if not os.access(path, os.X_OK) or subprocess.run(['bash', '-n', str(path)]).returncode:
            errors.append(f'Missing or invalid local scheduler command: {name}')
    for path in templates:
        text = path.read_text()
        if not text.startswith("#!/"):
            errors.append(f"Shebang is not first line: {path.relative_to(ROOT)}")
        if BAD.search(text):
            errors.append(f"Private/absolute path: {path.relative_to(ROOT)}")
        if re.search(r"^#SBATCH --(partition|qos|account)=\$\{", text, re.M):
            errors.append(f"Unrendered scheduler setting in {path.relative_to(ROOT)}")
        if not args.skip_sbatch:
            rendered = (text.replace("@PARTITION@", os.environ.get("FIN516_PARTITION", "")).replace("@QOS@", os.environ.get("FIN516_QOS", ""))
                        .replace("@ACCOUNT_DIRECTIVE@", "").replace("@LOG_DIR@", "/tmp")
                        .replace("@PACKAGE_DIR@", str(P)).replace("@COMMAND@", "true")
                        .replace("@CPUS@", "1").replace("@MEM@", "2G")
                        .replace("@TIME@", "00:05:00"))
            rendered = rendered.replace("#SBATCH --partition=\n", "").replace("#SBATCH --qos=\n", "")
            with tempfile.NamedTemporaryFile(mode="w", suffix=".sbatch") as tmp:
                tmp.write(rendered)
                tmp.flush()
                result = subprocess.run(["sbatch", "--test-only", tmp.name], text=True,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode:
                errors.append(f"sbatch --test-only {path.name}: {result.stdout.strip()}")
        result = subprocess.run(["bash", "-n", str(path)], text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            errors.append(f"bash -n {path.name}: {result.stdout.strip()}")
    if errors:
        print("STATIC GATE FAIL")
        print("\n".join(f"- {error}" for error in errors))
        return 1
    print(f"STATIC GATE PASS: {len(templates)} templates, DAG, imports, paths")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
