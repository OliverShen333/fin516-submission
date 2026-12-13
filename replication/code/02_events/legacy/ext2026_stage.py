"""Run one stage for the 2026 months. Usage: python ext2026_stage.py <stage>  (array ids 1..11 -> months 2026-01..2026-11)"""
import ext2026_common
import os,sys
stage=sys.argv[1]
if 'SLURM_ARRAY_TASK_ID' in os.environ:os.environ['SLURM_ARRAY_TASK_ID']=str(71+int(os.environ['SLURM_ARRAY_TASK_ID']))
from pathlib import Path
import config
R=config.DATA_DIR
EXTF=R/'derived/stage3_formation_v1/ext2026'
if stage=='features':
    import stage2_rms_full as m;m.features()
elif stage=='outcomes':
    import stage2_rms_full as m;m.outcomes()
elif stage=='formation':
    import stage3_formation as m;m.monthly()
elif stage=='period':
    import stage3_period as m;m.F=EXTF;m.monthly()
elif stage=='continuous':
    import stage3_continuous as m;m.F=EXTF;m.monthly()
elif stage=='extract':
    import stage3_event_regression as m;m.F=EXTF;m.extract()
else:raise SystemExit('unknown stage')
