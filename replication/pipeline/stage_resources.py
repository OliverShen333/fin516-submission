"""Scheduling data for the task builders: the Slurm time limit of a stage comes from stages.json.

Resources are scheduling data. They live in pipeline/stages.json and in the task builders'
resource records, outside every numerical scope, so changing them never changes a numerical hash.
"""
import json
from pathlib import Path

P = Path(__file__).resolve().parents[1]


def time_seconds(stage):
    """Time limit of a stage in seconds, from its 'time' (HH:MM:SS) in pipeline/stages.json."""
    hours, minutes, seconds = map(int, json.loads((P/'pipeline/stages.json').read_text())['stages'][stage]['resources']['time'].split(':'))
    return hours*3600+minutes*60+seconds
