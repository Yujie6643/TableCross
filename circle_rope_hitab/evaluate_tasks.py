"""Use task scorers on successful predictions; report coverage separately."""
import argparse
import importlib
import json
from pathlib import Path
import sys

EVAL_DIR = Path(__file__).resolve().parents[1] / 'eval_scripts'
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))


def evaluate(dataset, records, predictions):
    if dataset == 'hitab':
        from .evaluate import evaluate as hitab_evaluate
        return hitab_evaluate(records, predictions)
    if dataset not in ('tabfact', 'fetaqa', 'col_type'):
        raise ValueError(f'Unknown dataset: {dataset}')
    if not records:
        raise ValueError('Empty test set')
    by_index = {}
    for pred in predictions:
        index = pred.get('index')
        if type(index) is not int or not 0 <= index < len(records) or index in by_index:
            raise ValueError(f'Invalid or duplicate prediction index: {index}')
        for field in ('output', 'answer'):
            if field in pred and pred[field] != records[index]['output']:
                raise ValueError(f'Gold mismatch at index {index}')
        by_index[index] = pred
    details = []
    for index, record in enumerate(records):
        gold = record['output']
        if not isinstance(gold, str) or not gold.strip():
            raise ValueError(f'Invalid gold at index {index}')
        pred = by_index.get(index, {'status': 'missing'})
        status = pred.get('status', 'ok')
        text = pred.get('predict', pred.get('prediction')) if status == 'ok' else ''
        if not isinstance(text, str):
            raise ValueError(f'Invalid prediction at index {index}')
        details.append(dict(index=index, output=gold, predict=text, status=status))
    scorer = importlib.import_module(f'eval_{dataset}').compute_metrics
    evaluated_details = [p for p in details if p['status'] == 'ok']
    if not evaluated_details:
        raise ValueError('No successfully evaluated samples; cannot compute metrics')
    scores = scorer(evaluated_details)
    evaluated = len(evaluated_details)
    missing = sum(p['status'] == 'missing' for p in details)
    metrics = dict(dataset=dataset, num_samples=len(records), num_evaluated=evaluated,
                   num_missing=missing, num_skipped=len(records)-evaluated-missing,
                   scale='0-100', evaluation_scope='evaluated_only',
                   coverage=100*evaluated/len(records),
                   **{key: value*100 for key, value in scores.items()})
    return metrics, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=('hitab', 'tabfact', 'fetaqa', 'col_type'))
    for name in ('data_path', 'pred_file', 'metrics_path', 'details_path'):
        parser.add_argument('--'+name, required=True)
    args = parser.parse_args()
    read = lambda path: json.loads(Path(path).read_text(encoding='utf-8-sig'))
    metrics, details = evaluate(args.dataset, read(args.data_path), read(args.pred_file))
    for path, value in ((args.metrics_path, metrics), (args.details_path, details)):
        Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
