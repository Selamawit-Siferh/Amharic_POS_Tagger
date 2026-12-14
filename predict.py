from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import pickle
import re
from typing import Any

import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "wic_final_hmm_model.pkl"

SENTENCE_END_TOKENS = {"።", "፧", "፡፡", "?", "!"}
PUNCTUATION_PATTERN = re.compile(r"(፡፡|[።፣፤፥፦፧፨?!.,;:\"'()\[\]/])")
RESULT_COLUMNS = ["Word", "Predicted tag", "Unknown"]


@lru_cache(maxsize=1)
def load_model(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    """Load and cache the trained first-order HMM model from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"HMM model file not found: {path}")

    with path.open("rb") as model_file:
        model = pickle.load(model_file)

    if not isinstance(model, dict):
        raise ValueError("Loaded HMM model must be a dictionary.")

    required_keys = {
        "all_tags",
        "vocabulary",
        "unk_token",
        "initial_probs",
        "transition_probs",
        "emission_probs",
    }
    missing_keys = required_keys - set(model.keys())
    if missing_keys:
        raise ValueError(
            f"HMM model is missing required keys: {sorted(missing_keys)}"
        )

    return model


def tokenize_sentences(text: str, vocabulary: set[str]) -> list[list[str]]:
    """Split Amharic text into tokenized sentences for HMM Viterbi decoding."""
    sentences: list[list[str]] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        current_sentence: list[str] = []
        for raw_token in stripped.split():
            if raw_token in vocabulary:
                pieces = [raw_token]
            else:
                pieces = [
                    piece
                    for piece in PUNCTUATION_PATTERN.split(raw_token)
                    if piece
                ]

            for token in pieces:
                current_sentence.append(token)
                if token in SENTENCE_END_TOKENS:
                    sentences.append(current_sentence)
                    current_sentence = []

        if current_sentence:
            sentences.append(current_sentence)

    return sentences


def predict_viterbi(words: list[str], model: dict[str, Any]) -> list[str]:
    """Predict the most probable POS tag sequence using Viterbi decoding."""
    if not words:
        return []

    tags: list[str] = model["all_tags"]
    vocabulary: set[str] = model["vocabulary"]
    unk_token: str = model["unk_token"]

    initial_probs: dict[str, float] = model["initial_probs"]
    transition_probs: dict[tuple[str, str], float] = model["transition_probs"]
    emission_probs: dict[tuple[str, str], float] = model["emission_probs"]

    prepared_words = [
        word if word in vocabulary else unk_token for word in words
    ]

    # 1. Initialization
    viterbi: list[dict[str, float]] = [{}]
    backpointer: list[dict[str, str | None]] = [{}]

    first_word = prepared_words[0]
    for tag in tags:
        initial_prob = initial_probs.get(tag, 0.0)
        emission_prob = emission_probs.get((tag, first_word), 0.0)

        if initial_prob > 0.0 and emission_prob > 0.0:
            viterbi[0][tag] = math.log(initial_prob) + math.log(emission_prob)
        else:
            viterbi[0][tag] = float("-inf")

        backpointer[0][tag] = None

    # 2. Recursion
    for t in range(1, len(prepared_words)):
        viterbi.append({})
        backpointer.append({})

        current_word = prepared_words[t]
        for current_tag in tags:
            emission_prob = emission_probs.get((current_tag, current_word), 0.0)
            best_score = float("-inf")
            best_previous_tag: str | None = tags[0]

            if emission_prob > 0.0:
                emission_log = math.log(emission_prob)
                for previous_tag in tags:
                    transition_prob = transition_probs.get(
                        (previous_tag, current_tag), 0.0
                    )
                    if transition_prob <= 0.0:
                        continue

                    score = (
                        viterbi[t - 1][previous_tag]
                        + math.log(transition_prob)
                        + emission_log
                    )
                    if score > best_score:
                        best_score = score
                        best_previous_tag = previous_tag

            viterbi[t][current_tag] = best_score
            backpointer[t][current_tag] = best_previous_tag

    # 3. Termination
    best_final_tag = max(viterbi[-1], key=lambda tag: viterbi[-1][tag])

    # 4. Backtracking
    best_path: list[str] = [best_final_tag]
    for t in range(len(prepared_words) - 1, 0, -1):
        previous_tag = backpointer[t][best_path[-1]]
        best_path.append(previous_tag if previous_tag is not None else tags[0])

    best_path.reverse()
    return best_path


def predict_text(text: str) -> pd.DataFrame:
    """Predict word-level POS tags for an Amharic sentence or paragraph."""
    if not isinstance(text, str) or not text.strip():
        return pd.DataFrame(columns=RESULT_COLUMNS)

    model = load_model()
    vocabulary: set[str] = model["vocabulary"]

    sentences = tokenize_sentences(text, vocabulary)
    rows: list[dict[str, Any]] = []

    for words in sentences:
        predicted_tags = predict_viterbi(words, model)
        for word, tag in zip(words, predicted_tags):
            rows.append(
                {
                    "Word": word,
                    "Predicted tag": tag,
                    "Unknown": word not in vocabulary,
                }
            )

    return pd.DataFrame(rows, columns=RESULT_COLUMNS)
