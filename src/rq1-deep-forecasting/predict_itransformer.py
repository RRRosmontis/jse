
import argparse
import json
from pathlib import Path
import sys

from itransformer_experiment import configure_cpu, reproduce_predictions


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    output = args.output.resolve() if args.output else run/'predictions_reloaded.csv'
    assert not output.exists(), f'Refusing to overwrite predictions: {output}'
    config = json.loads((run/'config.json').read_text(encoding='utf-8'))
    configure_cpu(config['seed'], config['torch_threads'])
    predictions = reproduce_predictions(run)
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output, index=False, encoding='utf-8-sig')
    print(f'Reloaded weights without training; saved {len(predictions)} prediction rows.')
