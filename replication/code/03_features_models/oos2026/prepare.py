"""Authorized cache builder: reuse delay23 build verbatim except dates and paths.

This entry point has never been run with the formal sample during the drill.
The adapter removes legacy development-only asserts after stronger whitelist/token
checks; all price filling, simple/log returns, feature and endpoint rules remain.
"""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
from importlib import import_module
import sys
from safety import BASE,ROOT,parser,authorize,months_between,audit,validate
from fit import dependencies,load

def main():
    args=authorize(parser(__doc__).parse_args(),training=False)
    c,_,_=dependencies(include_mlp=False)
    available=months_between('2020-01','2025-12') if args.sample=='pseudo2025' else months_between('2025-01','2026-11')
    out=args.output/'prepared'
    for p in ['cache','checks']:(out/p).mkdir(parents=True,exist_ok=True)
    def loader(months,tag):return load(c,args,months,tag)
    sys.path.insert(0,str(_fin_package.parent))
    builder=import_module('replication.code.04_trading.delay23.build')
    price_root=ROOT.parent/'stage2_rms_full_v1/features'
    for mo in args.months:
        k=available.index(mo); price_months=available[k:k+2]
        validate(args.sample,price_months)
        audit(args.output,'prices_'+mo,args.sample,price_months,[price_root/f'{m}.parquet' for m in price_months])
        builder.main(k,months=available,output=out,loader=loader,price_root=price_root,extension=True)

if __name__=='__main__':main()
