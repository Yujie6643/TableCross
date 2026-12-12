import argparse
from eval_common import clean_text, read_predictions, report


def parse_labels(text):
    return {label.strip() for label in clean_text(text).split(",") if label.strip()}


def compute_metrics(records):
    gold = [parse_labels(item["output"]) for item in records]
    pred = [parse_labels(item["predict"]) for item in records]
    if any(not labels for labels in gold):
        raise ValueError("Empty gold label set")
    # Preserve the original global (micro) aggregation; deduplicate labels per sample.
    true_positive = sum(len(g & p) for g, p in zip(gold, pred))
    gold_count = sum(map(len, gold))
    pred_count = sum(map(len, pred))
    recall = true_positive / gold_count
    f1 = 2 * true_positive / (gold_count + pred_count)
    precision = true_positive / pred_count if pred_count else 0.0
    return {"Precision": precision, "Recall": recall, "F1": f1}


def main(args):
    records = read_predictions(args.pred_file)
    report(compute_metrics(records), len(records), average="micro")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate column type micro Precision/Recall/F1.")
    parser.add_argument("--pred_file", required=True)
    main(parser.parse_args())
