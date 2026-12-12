import argparse
from nltk.tokenize import TreebankWordTokenizer
from nltk.translate.bleu_score import corpus_bleu
from rouge_score.rouge_scorer import RougeScorer
from eval_common import clean_text, read_predictions, report


def compute_metrics(records):
    tokenizer = TreebankWordTokenizer()
    references = [clean_text(item["output"]) for item in records]
    predictions = [clean_text(item["predict"]) for item in records]
    bleu = corpus_bleu([[tokenizer.tokenize(text)] for text in references],
                       [tokenizer.tokenize(text) for text in predictions],
                       weights=(0.25, 0.25, 0.25, 0.25))
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for reference, prediction in zip(references, predictions):
        scores = scorer.score(reference, prediction)
        for key in totals:
            totals[key] += scores[key].fmeasure
    return {"BLEU-4": bleu, "ROUGE-1": totals["rouge1"] / len(records),
            "ROUGE-2": totals["rouge2"] / len(records),
            "ROUGE-L": totals["rougeL"] / len(records)}


def main(args):
    records = read_predictions(args.pred_file)
    report(compute_metrics(records), len(records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate FeTaQA corpus BLEU-4 and mean ROUGE F1.")
    parser.add_argument("--pred_file", required=True)
    main(parser.parse_args())
