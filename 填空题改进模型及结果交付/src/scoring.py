"""Fill-blank scoring and official summary helpers.

EM follows the task's fill-blank rule: every blank must match one of the
accepted answers, and all blanks must be correct for the question to score 1.
Text normalization is intentionally conservative: NFKC + whitespace handling.
For math answers, whitespace and common LaTeX spacing commands are normalized,
because the official equivalent-expression rules are not included in the
student package. The accepted_per_blank variants supplied by the organizers
are always checked.
"""

from __future__ import annotations

import collections
import math
import re
import unicodedata
from typing import Any, Iterable


CHOICE_TYPES = ("single_choice", "multiple_choice")
ALL_TYPES = ("single_choice", "multiple_choice", "fill_blank")
ABNORMAL_REASONS = (
    "missing_prediction",
    "not_attempted",
    "request_failed",
    "parse_error",
    "invalid_format",
)


def is_math_subject(subject: str | None) -> bool:
    return str(subject or "") in {"数学", "math", "Math"}


def normalize_answer(text: Any, subject: str | None = None) -> str:
    value = unicodedata.normalize("NFKC", str(text)).strip()
    value = value.replace("−", "-").replace("\u00a0", " ")
    value = value.replace("$", "")
    if is_math_subject(subject):
        value = value.replace("\\left", "").replace("\\right", "")
        value = value.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
        value = re.sub(r"\s+", "", value)
        return value
    return re.sub(r"\s+", " ", value)


def blank_matches(prediction: Any, accepted_variants: Iterable[Any], subject: str | None = None) -> bool:
    pred = normalize_answer(prediction, subject)
    return any(pred == normalize_answer(variant, subject) for variant in accepted_variants)


def score_fill_prediction(
    prediction: list[Any] | None,
    accepted_per_blank: list[list[Any]],
    subject: str | None = None,
) -> tuple[int | None, str | None, list[bool]]:
    """Return (score, loss_reason, per_blank_matches).

    Invalid/missing predictions are anomalies and get score None. A wrong but
    structurally valid prediction gets score 0 and loss_reason "incorrect".
    """
    if prediction is None:
        return None, "parse_error", []
    if not isinstance(prediction, list) or len(prediction) != len(accepted_per_blank):
        return None, "invalid_format", []
    matches = [
        blank_matches(pred, accepted, subject)
        for pred, accepted in zip(prediction, accepted_per_blank)
    ]
    correct = all(matches)
    return (1 if correct else 0), (None if correct else "incorrect"), matches


def fill_em(
    rows: list[dict[str, Any]],
    predictions_by_id: dict[str, dict[str, Any]],
) -> tuple[int, int, float | None]:
    correct = 0
    expected = 0
    valid = 0
    for row in rows:
        if row.get("question_type") != "fill_blank":
            continue
        expected += 1
        pred = predictions_by_id.get(row["id"])
        score = pred.get("score") if pred else None
        if score is not None:
            valid += 1
            correct += int(score)
    return correct, expected, (correct / valid if valid else None)


def _char_tokens(value: str, subject: str | None = None) -> list[str]:
    norm = normalize_answer(value, subject)
    return list(re.sub(r"\s+", "", norm))


def bleu1_sentence(
    prediction: str,
    reference: str,
    subject: str | None = None,
    add_one_smoothing: bool = False,
) -> float:
    pred = _char_tokens(prediction, subject)
    ref = _char_tokens(reference, subject)
    if not pred or not ref:
        return 0.0
    pred_counts = collections.Counter(pred)
    ref_counts = collections.Counter(ref)
    hits = sum(min(count, ref_counts[token]) for token, count in pred_counts.items())
    if add_one_smoothing:
        precision = (hits + 1) / (len(pred) + 1)
    else:
        precision = hits / len(pred)
    bp = 1.0 if len(pred) >= len(ref) else math.exp(1 - len(ref) / len(pred))
    return bp * precision


def _join_answers(values: list[Any]) -> str:
    return " ".join(str(v) for v in values)


def bleu1_scores(
    rows: list[dict[str, Any]],
    predictions_by_id: dict[str, dict[str, Any]],
) -> dict[str, float | None]:
    """Compute question-level macro and corpus-level character BLEU-1.

    Each fill question compares the joined prediction strings against the
    joined canonical answers. Multi-blank questions are treated as one answer
    string per question. Invalid predictions are skipped for the valid-only
    macro and are also reported as zero in the strict/all version.
    """
    sentence_scores: list[float] = []
    strict_sentence_scores: list[float] = []
    total_pred_tokens = 0
    total_ref_tokens = 0
    total_hits = 0
    valid_questions = 0

    for row in rows:
        if row.get("question_type") != "fill_blank":
            continue
        accepted = row.get("accepted_per_blank") or []
        canonical = row.get("canonical_prediction") or []
        if not canonical and accepted:
            canonical = [variants[0] if variants else "" for variants in accepted]
        ref_text = _join_answers(canonical)
        pred_record = predictions_by_id.get(row["id"])
        pred_list = pred_record.get("prediction") if pred_record else None
        if not isinstance(pred_list, list) or len(pred_list) != len(canonical):
            strict_sentence_scores.append(0.0)
            continue
        pred_text = _join_answers(pred_list)
        score = bleu1_sentence(pred_text, ref_text, row.get("subject"))
        sentence_scores.append(score)
        strict_sentence_scores.append(score)
        valid_questions += 1

        pred_tokens = _char_tokens(pred_text, row.get("subject"))
        ref_tokens = _char_tokens(ref_text, row.get("subject"))
        pred_counts = collections.Counter(pred_tokens)
        ref_counts = collections.Counter(ref_tokens)
        total_hits += sum(min(c, ref_counts[t]) for t, c in pred_counts.items())
        total_pred_tokens += len(pred_tokens)
        total_ref_tokens += len(ref_tokens)

    corpus = None
    if total_pred_tokens:
        precision = total_hits / total_pred_tokens
        bp = 1.0
        if total_pred_tokens < total_ref_tokens:
            bp = math.exp(1 - total_ref_tokens / total_pred_tokens)
        corpus = bp * precision

    return {
        "macro": sum(sentence_scores) / len(sentence_scores) if sentence_scores else None,
        "strict_macro": sum(strict_sentence_scores) / len(strict_sentence_scores) if strict_sentence_scores else None,
        "corpus": corpus,
        "valid_questions": valid_questions,
    }


def _new_bucket() -> dict[str, Any]:
    return {
        "expected": 0,
        "attempted": 0,
        "valid": 0,
        "correct": 0,
        "incorrect": 0,
        "anomalies": 0,
        "coverage": 0.0,
        "anomaly_rate": 0.0,
        "accuracy": None,
    }


def _finish_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    expected = bucket["expected"]
    valid = bucket["valid"]
    bucket["correct"] = int(bucket["correct"])
    bucket["incorrect"] = int(bucket["incorrect"])
    bucket["anomalies"] = expected - valid
    bucket["coverage"] = round(valid / expected, 6) if expected else 0.0
    bucket["anomaly_rate"] = round((expected - valid) / expected, 6) if expected else 0.0
    bucket["accuracy"] = round(bucket["correct"] / valid, 6) if valid else None
    return bucket


def build_official_summary(
    meta_rows: list[dict[str, Any]],
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the official summary plus extra task-2 fill metrics."""
    meta_by_id = {row["id"]: row for row in meta_rows}
    record_by_id = {row["id"]: row for row in records}
    if len(record_by_id) != len(meta_by_id):
        raise ValueError("record ids do not match meta rows")

    by_type = {qtype: _new_bucket() for qtype in ALL_TYPES}
    by_stage: dict[str, dict[str, Any]] = collections.defaultdict(_new_bucket)
    by_subject: dict[str, dict[str, Any]] = collections.defaultdict(_new_bucket)
    anomaly_by_reason: collections.Counter[str] = collections.Counter()

    total = _new_bucket()
    reasons = {"correct": 0, "incorrect": 0}
    for meta in meta_rows:
        qid = meta["id"]
        qtype = meta["question_type"]
        rec = record_by_id[qid]
        stage = str(meta.get("school_stage") or "")
        subject = str(meta.get("subject") or "")
        loss_reason = rec.get("loss_reason")
        score = rec.get("score")
        attempted = loss_reason != "not_attempted"
        valid = score is not None
        correct = int(score == 1) if valid else 0
        incorrect = int(score == 0) if valid else 0

        for bucket in (total, by_type[qtype], by_stage[stage], by_subject[subject]):
            bucket["expected"] += 1
            bucket["attempted"] += int(attempted)
            bucket["valid"] += int(valid)
            bucket["correct"] += correct
            bucket["incorrect"] += incorrect

        if valid:
            reasons["correct"] += correct
            reasons["incorrect"] += incorrect
        else:
            if loss_reason in ABNORMAL_REASONS:
                anomaly_by_reason[loss_reason] += 1
            elif loss_reason not in (None,):
                anomaly_by_reason[str(loss_reason)] += 1

    for bucket in [total, *by_type.values(), *by_stage.values(), *by_subject.values()]:
        _finish_bucket(bucket)

    macro_values = [
        by_type[qtype]["accuracy"]
        for qtype in ALL_TYPES
        if by_type[qtype]["expected"] > 0
    ]
    macro = (
        round(sum(macro_values) / len(macro_values), 6)
        if macro_values and all(v is not None for v in macro_values)
        else None
    )

    summary = dict(total)
    summary["macro_by_type"] = macro
    summary["by_type"] = by_type
    summary["by_stage"] = dict(by_stage)
    summary["by_subject"] = dict(by_subject)
    summary["anomaly_by_reason"] = dict(anomaly_by_reason)

    fill_rows = [row for row in meta_rows if row["question_type"] == "fill_blank"]
    fill_meta_for_keys = []
    for row in fill_rows:
        rec = record_by_id[row["id"]]
        fill_meta_for_keys.append({**row, **rec})

    # Callers can add BLEU-1 themselves; this helper only returns EM-related
    # fields so it can be reused for choice-style validation too.
    extra = {
        "fill_expected": by_type["fill_blank"]["expected"],
        "fill_valid": by_type["fill_blank"]["valid"],
        "fill_correct": by_type["fill_blank"]["correct"],
        "fill_accuracy": by_type["fill_blank"]["accuracy"],
    }
    return summary, extra
