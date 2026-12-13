"""Read-only robustness stage upstream readiness check; no numerical imports or fallback."""
import argparse
import json
from pathlib import Path


def required(stage,month):
    y,m=map(int,month.split('-'))
    serial=y*12+m-1
    months=[f'{v//12}-{v%12+1:02d}' for v in range(serial-12,serial+1)]
    paths=[]
    for value in months:
        base='derived/signal_dataset_v1/'
        paths.append(base+('dev' if value<'2025' else 'lockbox_'+value[:4])+'/'+value+'.parquet')
        lag='wf_v30_oos2026/lags/K5' if value>='2026' else 'lags_v4/K5'
        paths.append(base+lag+'/'+value+'.parquet')
    if stage in ['Q1','MD']:
        for h in [1,5]:
            paths.append(f'derived/signal_dataset_v1/wf_v21_final23/tasks/{month}_h{h}_trees.parquet')
    if stage=='Q1':
        paths.append(f'derived/signal_dataset_v1/wf_v24_delay23/monthly/{month}.parquet')
    if stage=='MD':
        for h in [1,5]:
            paths.append(f'derived/signal_dataset_v1/wf_v21_final23/tasks/{month}_h{h}.parquet')
    return months,paths


def inspect(stage,month,data):
    data=Path(data).resolve()
    months,paths=required(stage,month)
    missing=[];escaped=[];present=[]
    for rel in paths:
        path=data/rel
        if not path.is_file():missing.append(rel)
        elif data not in path.resolve().parents:escaped.append(rel)
        else:present.append(rel)
    return dict(stage=stage,month=month,months=months,required=len(paths),
                missing=missing,escaped=escaped,present=present,
                ready=not missing and not escaped)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['Q1','Q2','MD'],required=True)
    parser.add_argument('--month',default='2021-01')
    parser.add_argument('--input-data',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=inspect(args.stage,args.month,args.input_data)
    text=json.dumps(result,indent=2)+'\n'
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text)
    print(text,end='')
    raise SystemExit(0 if result['ready'] else 1)


if __name__=='__main__':main()
