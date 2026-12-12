import argparse
from eval_common import clean_text, read_predictions, report
from table_utils import hmt_score


def parse_answer(text):
    parts = clean_text(text).split(">, <")
    return parts if len(parts) > 1 else parts[0]


def compute_metrics(records):
    # Retain the repository's HiTab numeric and answer-matching convention.
    correct = sum(hmt_score(parse_answer(item["predict"]), parse_answer(item["output"]))
                  for item in records)
    return {"ACC": correct / len(records)}


def main(args):
    records = read_predictions(args.pred_file)
    report(compute_metrics(records), len(records), matching="legacy_hitab")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate HiTab ACC.")
    parser.add_argument("--pred_file", required=True)
    main(parser.parse_args())
