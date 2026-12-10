
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    source = (ROOT/'timexer_experiment.py').read_text(encoding='utf-8')
    lines = source.splitlines(keepends=True)
    names = {'dump', 'configure_cpu', 'reseed', 'check_data_identity', 'load_phase',
             'model_spec', 'predict_scaled', 'predict_raw', 'prediction_rows',
             'baselines', 'metrics', 'environment_record'}
    bodies, found = [], set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            first = min([node.lineno] + [decorator.lineno for decorator in node.decorator_list])
            bodies.append(''.join(lines[first-1:node.end_lineno]))
            found.add(node.name)
    assert found == names
    header = '''"""Common daily utilities copied from the verified TimeXer pipeline."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import platform
import random
import sys
import numpy as np
import pandas as pd
import torch
from load_windows import load_windows, make_model_sequence
HERE = Path(__file__).resolve().parent

def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()

'''
    generated = {'daily_forecast_common.py': header + '\n\n'.join(bodies) + '\n'}
    for previous, current in [('run_timexer_smoke.py', 'run_itransformer_smoke.py'),
                              ('predict_timexer.py', 'predict_itransformer.py'),
                              ('verify_timexer_run.py', 'verify_itransformer_run.py')]:
        content = (ROOT/previous).read_text(encoding='utf-8')
        content = content.replace('DailyTimeXer', 'DailyITransformer').replace('TimeXer', 'iTransformer').replace('timexer', 'itransformer')
        if previous == 'run_timexer_smoke.py':
            content = content.replace("'predict_itransformer.py', 'load_windows.py')",
                                      "'predict_itransformer.py', 'load_windows.py', 'daily_forecast_common.py')")
        generated[current] = content
    config = json.loads((ROOT/'configs/smoke/timexer_fra.json').read_text(encoding='utf-8'))
    config['experiment'] = 'itransformer_fra_smoke_v1'
    config['native_model'].pop('patch_len')
    config['native_model']['output_attention'] = False
    config['native_model']['class_strategy'] = 'projection'
    config['adapter']['version'] = 'itransformer_daily_gap2_calendar_v1'
    config['adapter']['selected_native_channel'] = 'last input channel, local_ci'
    generated['configs/smoke/itransformer_fra.json'] = json.dumps(config, ensure_ascii=False, indent=2) + '\n'
    for name, content in generated.items():
        path = ROOT/name
        if path.exists():
            assert path.read_text(encoding='utf-8') == content, f'Refusing to replace changed entry: {name}'
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding='utf-8')
    record = {'purpose': 'Reuse identical data/training/evaluation rules with isolated model adapters',
              'timexer_original_files_modified': False,
              'generated': [{'path': n, 'sha256': hashlib.sha256((ROOT/n).read_bytes()).hexdigest()}
                            for n in generated]}
    (ROOT/'reports/itransformer_entry_generation.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    print('Created isolated iTransformer entries; existing TimeXer files unchanged.')


if __name__ == '__main__':
    main()
