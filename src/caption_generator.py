"""Notebook-faithful greedy and beam-search caption decoding."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

from .artifact_loader import ArtifactBundle


DECODING_METHODS = ("raw_greedy", "constrained_greedy", "beam_search")


def _as_numpy(value: Any) -> np.ndarray:
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value)


@dataclass(frozen=True)
class DecodingParameters:
    vocabulary: tuple[str, ...]
    max_caption_length: int
    padding_id: int
    oov_id: int
    start_id: int
    end_id: int
    minimum_words: int
    trigram_blocking: bool
    beam_width: int
    beam_candidate_pool: int
    length_normalization_alpha: float
    blocked_token_ids: tuple[int, ...]

    @classmethod
    def from_bundle(cls, bundle: ArtifactBundle) -> "DecodingParameters":
        project, decoding = bundle.project, bundle.decoding
        return cls(
            vocabulary=bundle.vocabulary,
            max_caption_length=int(project["max_caption_length"]),
            padding_id=int(project["padding_token_id"]),
            oov_id=int(project["oov_token_id"]),
            start_id=int(decoding["start_token_id"]),
            end_id=int(decoding["end_token_id"]),
            minimum_words=int(decoding["minimum_generated_words"]),
            trigram_blocking=bool(decoding["trigram_blocking"]),
            beam_width=int(decoding["beam_width"]),
            beam_candidate_pool=int(decoding["beam_candidate_pool"]),
            length_normalization_alpha=float(decoding["beam_length_normalization_alpha"]),
            blocked_token_ids=tuple(int(token_id) for token_id in decoding["blocked_token_ids"]),
        )

    @property
    def sequence_length(self) -> int:
        return self.max_caption_length - 1

    @property
    def blocked_always(self) -> frozenset[int]:
        return frozenset(self.blocked_token_ids)


class CaptionGenerator:
    """Decode a single 2048-dimensional image feature using the saved vocabulary."""

    def __init__(self, decoder: Any, parameters: DecodingParameters):
        self.decoder = decoder
        self.params = parameters

    def generate(self, feature: np.ndarray, method: str) -> str:
        token_ids = self.generate_token_ids(feature, method)
        return " ".join(self.ids_to_tokens(token_ids)).strip()

    def generate_token_ids(self, feature: np.ndarray, method: str) -> list[int]:
        """Return the generated IDs (excluding startseq, including endseq when emitted)."""
        if method not in DECODING_METHODS:
            raise ValueError(f"Unknown decoding method: {method}")
        normalized = np.asarray(feature, dtype=np.float32)
        if normalized.ndim == 1:
            normalized = normalized[None, :]
        if normalized.shape != (1, 2048):
            raise ValueError("Encoder feature must have shape (1, 2048)")

        if method == "raw_greedy":
            return self._greedy(normalized, constrained=False)
        elif method == "constrained_greedy":
            return self._greedy(normalized, constrained=True)
        return self._beam_search(normalized)

    def _predict(self, features: np.ndarray, decoder_inputs: np.ndarray, position: int) -> np.ndarray:
        outputs = self.decoder([features, decoder_inputs], training=False)
        probabilities = _as_numpy(outputs)
        if probabilities.ndim != 3 or probabilities.shape[2] != len(self.params.vocabulary):
            raise RuntimeError("Decoder returned an unexpected output shape")
        return probabilities[:, position, :]

    def token_is_allowed(self, candidate_id: int, history_ids: Iterable[int]) -> bool:
        p = self.params
        candidate_id = int(candidate_id)
        history = [int(token_id) for token_id in history_ids]
        if candidate_id in p.blocked_always:
            return False
        generated = [
            token_id
            for token_id in history
            if token_id not in {p.padding_id, p.start_id, p.end_id}
        ]
        if candidate_id == p.end_id and len(generated) < p.minimum_words:
            return False
        if generated and candidate_id == generated[-1]:
            return False
        if p.trigram_blocking and candidate_id != p.end_id and len(generated) >= 2:
            proposed = tuple(generated[-2:] + [candidate_id])
            existing = {
                tuple(generated[index : index + 3])
                for index in range(max(0, len(generated) - 2))
            }
            if proposed in existing:
                return False
        return True

    def ids_to_tokens(self, token_ids: Iterable[int]) -> list[str]:
        tokens: list[str] = []
        for raw_id in token_ids:
            token_id = int(raw_id)
            if token_id == self.params.end_id:
                break
            if token_id in self.params.blocked_always:
                continue
            if 0 <= token_id < len(self.params.vocabulary):
                token = self.params.vocabulary[token_id]
                if token and token != "[UNK]":
                    tokens.append(token)
        return tokens

    def _greedy(self, feature: np.ndarray, constrained: bool) -> list[int]:
        p = self.params
        decoder_inputs = np.zeros((1, p.sequence_length), dtype=np.int32)
        decoder_inputs[0, 0] = p.start_id
        history = [p.start_id]
        for position in range(p.sequence_length):
            probabilities = self._predict(feature, decoder_inputs, position)[0]
            if constrained:
                candidate_id = p.end_id
                for ranked_id in np.argsort(probabilities)[::-1][:100]:
                    if self.token_is_allowed(int(ranked_id), history):
                        candidate_id = int(ranked_id)
                        break
            else:
                candidate_id = int(np.argmax(probabilities))
            history.append(candidate_id)
            if candidate_id == p.end_id:
                break
            next_position = position + 1
            if next_position < p.sequence_length:
                decoder_inputs[0, next_position] = candidate_id
        return history[1:]

    def normalized_beam_score(self, log_probability: float, generated_length: int) -> float:
        penalty = ((5.0 + max(1, generated_length)) / 6.0) ** self.params.length_normalization_alpha
        return log_probability / penalty

    def _beam_search(self, feature: np.ndarray) -> list[int]:
        p = self.params
        beams = [{"sequence": [p.start_id], "log_probability": 0.0, "ended": False}]
        for position in range(p.sequence_length):
            active = [beam for beam in beams if not beam["ended"]]
            if not active:
                break
            feature_batch = np.repeat(feature, len(active), axis=0).astype(np.float32)
            decoder_batch = np.zeros((len(active), p.sequence_length), dtype=np.int32)
            for row_index, beam in enumerate(active):
                sequence = beam["sequence"][: p.sequence_length]
                decoder_batch[row_index, : len(sequence)] = sequence
            probabilities = self._predict(feature_batch, decoder_batch, position)
            import tensorflow as tf

            top_probabilities, top_ids = tf.math.top_k(
                probabilities,
                k=p.beam_candidate_pool,
            )
            top_probabilities = top_probabilities.numpy()
            top_ids = top_ids.numpy()
            candidates = [beam for beam in beams if beam["ended"]]
            for row_index, beam in enumerate(active):
                allowed: list[tuple[float, int]] = []
                for probability, candidate_id in zip(
                    top_probabilities[row_index],
                    top_ids[row_index],
                ):
                    if self.token_is_allowed(int(candidate_id), beam["sequence"]):
                        allowed.append((float(probability), int(candidate_id)))
                    if len(allowed) >= p.beam_width:
                        break
                if not allowed:
                    allowed = [(1e-9, p.end_id)]
                for probability, candidate_id in allowed:
                    candidates.append(
                        {
                            "sequence": beam["sequence"] + [candidate_id],
                            "log_probability": beam["log_probability"] + math.log(max(probability, 1e-12)),
                            "ended": candidate_id == p.end_id,
                        }
                    )
            beams = sorted(
                candidates,
                key=lambda item: self.normalized_beam_score(
                    item["log_probability"], len(item["sequence"]) - 1
                ),
                reverse=True,
            )[: p.beam_width]

        ended = [beam for beam in beams if beam["ended"]]
        candidates = ended if ended else beams
        best = max(
            candidates,
            key=lambda item: self.normalized_beam_score(
                item["log_probability"], len(item["sequence"]) - 1
            ),
        )
        return best["sequence"][1:]
