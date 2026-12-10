# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import sys
sys.path.insert(0,_fin_config.resolve('repo', 'code/oos2026'))
"""Authorized cache builder: reuse delay23 build verbatim except dates and paths.

This entry point has never been run with the formal sample during the drill.
The adapter removes legacy development-only asserts after stronger whitelist/token
checks; all price filling, simple/log returns, feature and endpoint rules remain.
"""
import ast
import sys
from safety import BASE,ROOT,parser,authorize,months_between,audit,validate
from fit_adapted import dependencies,load

def main():
    args=authorize(parser(__doc__).parse_args(),training=False)
    c,_,_=dependencies()
    available=months_between('2020-01','2025-12') if args.sample=='pseudo2025' else months_between('2025-01','2026-11')
    ns={k:getattr(c,k) for k in dir(c) if not k.startswith('__')}
    out=args.output/'prepared'
    for p in ['cache','checks']:(out/p).mkdir(parents=True,exist_ok=True)
    def loader(months,tag):return load(c,args,months,tag)
    ns.update(OUT=out,DEV_MONTHS=available,load=loader)
    tree=ast.parse((BASE/'code/delay23/build.py').read_text())
    class Adapt(ast.NodeTransformer):
        def visit_Assert(self,node):
            text=ast.unparse(node.test)
            return None if '2025-12' in text or '2026-' in text else node
    nodes=[node for node in tree.body if isinstance(node,(ast.FunctionDef,ast.Import,ast.ImportFrom)) and not isinstance(node,ast.ImportFrom)]
    ns['PRICE_ROOT']=ROOT.parent/'stage2_rms_full_v1/features'
    exec(compile(ast.fix_missing_locations(Adapt().visit(ast.Module(body=nodes,type_ignores=[]))),'frozen_delay23_build','exec'),ns)
    for mo in args.months:
        k=available.index(mo); price_months=available[k:k+2]
        validate(args.sample,price_months)
        audit(args.output,'prices_'+mo,args.sample,price_months,[ns['PRICE_ROOT']/f'{m}.parquet' for m in price_months])
        ns['main'](k)

if __name__=='__main__':main()
