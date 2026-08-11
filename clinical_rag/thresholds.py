from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Sequence

import numpy as np


@dataclass(frozen=True)
class CalibrationExample:
    question: str
    passage: str
    relevant: bool


@dataclass(frozen=True)
class CalibrationResult:
    max_distance: float
    precision: float
    recall: float
    f_beta: float
    positives: int
    negatives: int
    met_minimum_precision: bool


def load_calibration_examples(path: Path) -> List[CalibrationExample]:
    examples: List[CalibrationExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on calibration line {line_number}: {error}") from error
            if not isinstance(item.get("question"), str) or not item["question"].strip():
                raise ValueError(f"Calibration line {line_number} needs a non-empty question.")
            if not isinstance(item.get("passage"), str) or not item["passage"].strip():
                raise ValueError(f"Calibration line {line_number} needs a non-empty passage.")
            if not isinstance(item.get("relevant"), bool):
                raise ValueError(f"Calibration line {line_number} needs boolean relevant.")
            examples.append(
                CalibrationExample(
                    question=item["question"].strip(),
                    passage=item["passage"].strip(),
                    relevant=item["relevant"],
                )
            )
    positives = sum(example.relevant for example in examples)
    negatives = len(examples) - positives
    if positives < 2 or negatives < 2:
        raise ValueError("Calibration requires at least two positive and two negative examples.")
    return examples


def cosine_distances(query_vectors: np.ndarray, passage_vectors: np.ndarray) -> np.ndarray:
    if query_vectors.shape != passage_vectors.shape:
        raise ValueError("Query and passage embedding arrays must have identical shapes.")
    query_norms = np.linalg.norm(query_vectors, axis=1, keepdims=True)
    passage_norms = np.linalg.norm(passage_vectors, axis=1, keepdims=True)
    query_vectors = query_vectors / np.clip(query_norms, 1e-12, None)
    passage_vectors = passage_vectors / np.clip(passage_norms, 1e-12, None)
    return 1.0 - np.sum(query_vectors * passage_vectors, axis=1)


def choose_threshold(
    distances: Sequence[float],
    labels: Sequence[bool],
    minimum_precision: float = 0.90,
    beta: float = 0.5,
) -> CalibrationResult:
    """Choose the highest-recall cutoff meeting precision, else best F-beta."""
    if len(distances) != len(labels) or not distances:
        raise ValueError("Distances and labels must be non-empty and have equal length.")
    if not 0 < minimum_precision <= 1:
        raise ValueError("minimum_precision must be in (0, 1].")
    if beta <= 0:
        raise ValueError("beta must be positive.")

    values = sorted({float(value) for value in distances})
    epsilon = 1e-7
    thresholds = [max(0.0, values[0] - epsilon)]
    thresholds.extend((left + right) / 2.0 for left, right in zip(values, values[1:]))
    thresholds.append(values[-1] + epsilon)
    positives = sum(bool(label) for label in labels)
    negatives = len(labels) - positives
    beta_squared = beta * beta
    rows = []
    for threshold in thresholds:
        predictions = [distance <= threshold for distance in distances]
        tp = sum(prediction and label for prediction, label in zip(predictions, labels))
        fp = sum(prediction and not label for prediction, label in zip(predictions, labels))
        fn = positives - tp
        precision = tp / (tp + fp) if tp + fp else 1.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        denominator = beta_squared * precision + recall
        f_beta = (
            (1 + beta_squared) * precision * recall / denominator
            if denominator
            else 0.0
        )
        rows.append((threshold, precision, recall, f_beta))

    eligible = [row for row in rows if row[1] >= minimum_precision and row[2] > 0]
    if eligible:
        selected = max(eligible, key=lambda row: (row[2], row[1], -row[0]))
        met_precision = True
    else:
        selected = max(rows, key=lambda row: (row[3], row[1], row[2], -row[0]))
        met_precision = False
    return CalibrationResult(
        max_distance=float(selected[0]),
        precision=float(selected[1]),
        recall=float(selected[2]),
        f_beta=float(selected[3]),
        positives=positives,
        negatives=negatives,
        met_minimum_precision=met_precision,
    )


def calibrate_with_encoder(
    examples: Iterable[CalibrationExample],
    encode_queries: Callable[[List[str]], np.ndarray],
    encode_passages: Callable[[List[str]], np.ndarray],
    minimum_precision: float = 0.90,
) -> CalibrationResult:
    materialized = list(examples)
    query_vectors = np.asarray(encode_queries([item.question for item in materialized]))
    passage_vectors = np.asarray(encode_passages([item.passage for item in materialized]))
    distances = cosine_distances(query_vectors, passage_vectors)
    return choose_threshold(
        distances.tolist(),
        [item.relevant for item in materialized],
        minimum_precision=minimum_precision,
    )
