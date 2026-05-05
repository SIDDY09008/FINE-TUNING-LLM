import re
import string
from collections import Counter


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = " ".join(text.split())
    return text


def compute_exact_match(prediction, ground_truth):
    return int(normalize_text(prediction) == normalize_text(ground_truth))


def compute_f1(prediction, ground_truth):
    pred_tokens = normalize_text(prediction).split()
    truth_tokens = normalize_text(ground_truth).split()

    if not pred_tokens or not truth_tokens:
        return int(pred_tokens == truth_tokens)

    common = Counter(pred_tokens) & Counter(truth_tokens)
    num_common = sum(common.values())

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(truth_tokens)
    f1 = 2 * precision * recall / (precision + recall)

    return f1


def evaluate_predictions(predictions, ground_truths):
    exact_matches = []
    f1_scores = []

    for pred, truth in zip(predictions, ground_truths):
        exact_matches.append(compute_exact_match(pred, truth))
        f1_scores.append(compute_f1(pred, truth))

    return {
        "exact_match": sum(exact_matches) / len(exact_matches) * 100,
        "f1": sum(f1_scores) / len(f1_scores) * 100,
    }
