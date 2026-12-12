"""Inspect final model and result artifacts without importing GPU dependencies."""
import argparse
import json
import math
import sys
from pathlib import Path


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return None


def final_model(directory, mode):
    config = read_json(directory / 'config.json')
    if not isinstance(config, dict) or config.get('AGE_mode') != mode:
        return False
    if config.get('circle_input_layout') != 'whole_table' or config.get('enable_table_blocks') is not False:
        return False
    # Intermediate checkpoint-* directories are deliberately not searched.
    for name in ('model.safetensors', 'pytorch_model.bin'):
        path = directory / name
        if path.is_file() and path.stat().st_size:
            return True
    for name in ('model.safetensors.index.json', 'pytorch_model.bin.index.json'):
        index = read_json(directory / name)
        if isinstance(index, dict) and index.get('weight_map'):
            shards = set(index['weight_map'].values())
            if all((directory / shard).is_file() and (directory / shard).stat().st_size for shard in shards):
                return True
    return False


def resolve_directory(directory, fallbacks, mode, dataset=None, test_data=None):
    # Results survive intentional deletion of large model weights. Prefer the
    # most advanced usable stage across both current and historical locations.
    if dataset is not None and test_data is not None:
        results = [(p, result_status(p, dataset, mode, test_data))
                   for p in (directory, *fallbacks)]
        for action in ('done', 'score'):
            for candidate, candidate_action in results:
                if candidate_action == action:
                    return candidate
    # A newly created directory (e.g. containing only train.log) must not hide
    # a completed model in an older output layout.
    for candidate in (directory, *fallbacks):
        if final_model(candidate, mode):
            return candidate
    for candidate in (directory, *fallbacks):
        if not candidate.is_dir():
            continue
        artifacts = [p.name for p in candidate.iterdir()
                     if p.name == 'config.json' or p.name.startswith('checkpoint-')
                     or p.suffix in ('.safetensors', '.bin')]
        if artifacts:
            config = read_json(candidate / 'config.json') or {}
            result_dir = candidate / f'{dataset}_test' if dataset else candidate
            metrics = read_json(result_dir / 'metrics.json')
            result_files = [p.name for p in result_dir.iterdir()] if result_dir.is_dir() else []
            raise ValueError(
                f'Existing model/checkpoint artifacts could not be verified: {candidate}; '
                f'expected AGE_mode={mode}, found AGE_mode={config.get("AGE_mode")}, '
                f'circle_input_layout={config.get("circle_input_layout")}, '
                f'enable_table_blocks={config.get("enable_table_blocks")}; '
                f'files={artifacts[:8]}. Refusing automatic retraining. '
                f'Result directory={result_dir}; result_files={result_files}; metrics={metrics}. '
                'No reusable scoring result or complete predictions were found. '
                'Check where the completed evaluation results were saved.')
    return directory


def result_status(directory, dataset, mode, test_data, result_directory=None):
    result = result_directory if result_directory is not None else directory / f'{dataset}_test'
    if not result.is_dir():
        return None
    config = read_json(directory / 'config.json')
    if isinstance(config, dict) and config.get('AGE_mode', mode) != mode:
        return None
    records = read_json(test_data)
    if not isinstance(records, list) or not records:
        raise ValueError(f'Missing or invalid test data: {test_data}')
    metrics = read_json(result / 'metrics.json')
    keys = {'hitab': ('ACC',), 'fetaqa': ('BLEU-4', 'ROUGE-1', 'ROUGE-2', 'ROUGE-L'),
            'tabfact': ('ACC','Precision','Recall','F1'), 'col_type': ('Precision','Recall','F1')}[dataset]
    metrics_complete = (
        isinstance(metrics, dict) and metrics.get('num_samples') == len(records)
        and metrics.get('dataset', dataset) == dataset
        and all(type(metrics.get(key)) in (int, float) and math.isfinite(metrics[key]) for key in keys)
    )
    # A completed metrics file is sufficient evidence after archive cleanup.
    # Predictions and per-example details need not be retained forever.
    if not (result / 'predictions.json').exists():
        return 'done' if metrics_complete else None
    predictions = read_json(result / 'predictions.json')
    if not isinstance(predictions, list) or len(predictions) != len(records):
        return None
    indices = set()
    for pred in predictions:
        if not isinstance(pred, dict):
            return None
        i = pred.get('index')
        if type(i) is not int or not 0 <= i < len(records) or i in indices:
            return None
        indices.add(i)
        if pred.get('output', pred.get('answer')) != records[i].get('output'):
            return None
        if pred.get('status', 'ok') == 'ok' and not isinstance(pred.get('predict', pred.get('prediction')), str):
            return None
    return 'done' if metrics_complete else 'score'


def status(directory, dataset, mode, test_data):
    result = result_status(directory, dataset, mode, test_data)
    if result is not None:
        return result
    return 'infer' if final_model(directory, mode) else 'train'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--fallback', type=Path, action='append', default=[])
    parser.add_argument('--dataset', choices=('hitab', 'fetaqa', 'tabfact', 'col_type'), required=True)
    parser.add_argument('--mode', required=True)
    parser.add_argument('--test-data', type=Path, required=True)
    args = parser.parse_args()
    try:
        directory = resolve_directory(args.directory, args.fallback, args.mode, args.dataset, args.test_data)
        action = status(directory, args.dataset, args.mode, args.test_data)
    except ValueError as error:
        parser.exit(2, f'[STATUS ERROR] {error}\n')
    print(f'[STATUS] checked={[str(p) for p in (args.directory, *args.fallback)]}; '
          f'selected={directory}; action={action}', file=sys.stderr)
    print(f'{directory}\t{action}')


if __name__ == '__main__':
    main()
