"""Inventory literal manuscript numerals separately from computed ledger claims.

This report is a review inventory, not a semantic proof that all literals are
definitions. TeX labels, paths, citations and registered number uses are removed.
"""
from pathlib import Path
import json
import re


def audit(paper,output):
    paper=Path(paper);records=[]
    for path in [paper/'main.tex',*(paper/'sections').glob('*.tex')]:
        for line_number,line in enumerate(path.read_text().splitlines(),1):
            text=re.sub(r'(?<!\\)%.*','',line)
            text=re.sub(r'\\(?:num(?:ci)?|stackci|ref|eqref|label|cite\w*|path|input|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}','',text)
            numerals=re.findall(r'(?<![A-Za-z])\d+(?:[.,]\d+)*',text)
            if not numerals:continue
            # Classification is deliberately conservative; no automatic assertion
            # that an empirical literal is justified by matching a frozen value.
            records.append(dict(source=str(path.relative_to(paper)),line=line_number,numerals=numerals,
                                classification='review_required',text=text.strip()))
    Path(output).write_text(json.dumps(dict(note='Literal numeral inventory; definitions, dates, model names and empirical claims require source-context review.',entries=records),indent=2)+'\n')
    return len(records)
