"""Compare two paper trees without changing them (Ghostscript + numpy + Pillow).
Usage: python replication/compare_paper_build.py REFERENCE_PAPER REBUILT_PAPER OUTPUT_DIR
Rendered PNGs and per-page extracted text remain in OUTPUT_DIR.
"""
from pathlib import Path
import hashlib, json, re, subprocess, sys
import numpy as np
from PIL import Image

pdf_only = sys.argv[1:2] == ['--pdf-only']
arguments = sys.argv[2:] if pdf_only else sys.argv[1:]
ref, new, out = map(lambda x: Path(x).resolve(), arguments)
out.mkdir(parents=True, exist_ok=True)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def gs(pdf, dest, device, dpi=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE="+device]
    if dpi:
        cmd += ["-r"+str(dpi)]
    subprocess.run(cmd+["-sOutputFile="+str(dest), str(pdf)], check=True)
def boundary(p):
    return re.search(r"\\newlabel\{MainEndBoundary\}\{\{[^}]*\}\{([^}]+)\}", (p/"build/main.aux").read_text()).group(1)
def pixel_pair(a, b):
    x, y = np.asarray(Image.open(a)), np.asarray(Image.open(b))
    if x.shape != y.shape:
        return {"same_shape":False, "ref_shape":list(x.shape), "new_shape":list(y.shape)}
    d = np.abs(x.astype(np.int16)-y.astype(np.int16))
    return {"same_shape":True, "changed_pixels":int(np.count_nonzero(np.any(d!=0,axis=2))), "max_channel_difference":int(d.max())}
for name, p in [("reference",ref), ("rebuilt",new)]:
    pdf = p if pdf_only else p/"build/main.pdf"
    gs(pdf,out/name/"text/page-%03d.txt","txtwrite")
    gs(pdf,out/name/"pages/page-%03d.png","png16m",144)
ra, rb = sorted((out/"reference/text").glob("*.txt")), sorted((out/"rebuilt/text").glob("*.txt"))
pa, pb = sorted((out/"reference/pages").glob("*.png")), sorted((out/"rebuilt/pages").glob("*.png"))
report = {"dpi":144, "reference_sha256":sha(ref if pdf_only else ref/"build/main.pdf"),"rebuilt_sha256":sha(new if pdf_only else new/"build/main.pdf"),
          "pages":[len(pa),len(pb)], "boundary_pages":None if pdf_only else [boundary(ref),boundary(new)],
          "text_different_pages":[i for i,(a,b) in enumerate(zip(ra,rb),1) if a.read_bytes()!=b.read_bytes()],
          "page_pixels":{str(i):pixel_pair(a,b) for i,(a,b) in enumerate(zip(pa,pb),1)}}
if pdf_only:
    (out/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    raise SystemExit(0)
# Only current includegraphics targets; figures not included are irrelevant to this build.
includes = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", "\n".join(p.read_text() for p in (ref/"sections").glob("*.tex")))))
report["figures"]={}
for relative in includes:
    a, b = ref/relative, new/relative
    stem = a.stem
    ga,gb = out/"reference/figures"/(stem+".png"),out/"rebuilt/figures"/(stem+".png")
    gs(a,ga,"png16m",144); gs(b,gb,"png16m",144)
    report["figures"][relative] = pixel_pair(ga,gb)
report["table_differences"]=[p.name for p in (ref/"tables").glob("*.tex") if p.read_bytes()!=(new/"tables"/p.name).read_bytes()]
report["ledger_identical"]=sha(ref/"ledger/ledger.csv")==sha(new/"ledger/ledger.csv")
report["tex_source_identical"]=all(p.read_bytes()==(new/p.relative_to(ref)).read_bytes() for p in ref.rglob("*.tex") if "tables" not in p.parts and "build" not in p.parts)
(out/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))

