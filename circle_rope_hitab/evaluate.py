"""HiTab ACC on successful predictions using the original answer matcher."""
import argparse
import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parents[1] / 'eval_scripts'
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))
from eval_hitab import parse_answer
from table_utils import hmt_score


def evaluate(records, predictions):
    if not records:
        raise ValueError('Empty test set')
    by_index = {}
    for prediction in predictions:
        index = prediction.get('index')
        if type(index) is not int or not 0 <= index < len(records):
            raise ValueError(f'Invalid prediction index: {index}')
        if index in by_index:
            raise ValueError(f'Duplicate prediction index: {index}')
        by_index[index] = prediction
    correct = evaluated = skipped = missing = 0
    details = []
    for index, record in enumerate(records):
        gold = record.get('output')
        if not isinstance(gold, str) or not gold.strip():
            raise ValueError(f'Empty or non-string gold answer at index {index}')
        pred = by_index.get(index)
        score = 0
        text = None
        if pred is None:
            missing += 1
            status = 'missing'
        elif pred.get('status', 'ok') != 'ok':
            skipped += 1
            status = pred['status']
        else:
            text = pred.get('predict', pred.get('prediction'))
            if not isinstance(text, str):
                raise ValueError(f'Non-string prediction at index {index}')
            for field in ('output', 'answer'):
                if field in pred and pred[field] != gold:
                    raise ValueError(f'Gold answer mismatch at index {index}; verify test file/order')
            evaluated += 1
            score = int(hmt_score(parse_answer(text), parse_answer(gold)))
            status = 'ok'
        correct += score
        details.append(dict(index=index, output=gold, predict=text, status=status, correct=bool(score)))
    if not evaluated:
        raise ValueError('No successfully evaluated samples; cannot compute metrics')
    metrics = dict(num_samples=len(records), num_evaluated=evaluated, num_skipped=skipped,
                   num_missing=missing, num_correct=correct, scale='0-100', matching='legacy_hitab',
                   evaluation_scope='evaluated_only',
                   ACC=100 * correct / evaluated,
                   ACC_evaluated_only=100 * correct / evaluated if evaluated else None,
                   coverage=100 * evaluated / len(records))
    return metrics, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--pred_file', required=True)
    parser.add_argument('--metrics_path')
    parser.add_argument('--details_path')
    args = parser.parse_args()
    read = lambda p: json.loads(Path(p).read_text(encoding='utf-8-sig'))
    metrics, details = evaluate(read(args.data_path), read(args.pred_file))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    for path, value in [(args.metrics_path, metrics), (args.details_path, details)]:
        if path:
            destination = Path(path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
