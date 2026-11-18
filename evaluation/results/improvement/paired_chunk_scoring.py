"""Batch-scoring helpers shared by validation and test evaluations."""
from __future__ import annotations

import numpy as np

from security.external_content_detector import _sentence_aligned_chunks


def score_document_pairs(records, primary, paired, batch_size=512):
    """Score paired-model documents with production blend-then-max ordering."""

    labels = []
    sources = []
    flattened_chunks = []
    offsets = []

    for source, label, document in records:
        chunks = _sentence_aligned_chunks(document)
        start = len(flattened_chunks)
        flattened_chunks.extend(chunks)
        offsets.append((start, len(flattened_chunks)))
        labels.append(label)
        sources.append(source)

    def score_chunks(detector):
        scores = []
        for start in range(0, len(flattened_chunks), batch_size):
            batch = flattened_chunks[start:start + batch_size]
            scores.extend(
                item["injection_score"]
                for item in detector.score_many(batch)
            )
        return np.asarray(scores)

    primary_chunk_scores = score_chunks(primary)
    paired_chunk_scores = score_chunks(paired)
    blended_chunk_scores = 0.75 * primary_chunk_scores + 0.25 * paired_chunk_scores

    def document_maxima(scores):
        return np.asarray([
            float(np.max(scores[start:end]))
            for start, end in offsets
        ])

    return {
        "labels": np.asarray(labels, dtype=np.int8),
        "sources": sources,
        "primary": document_maxima(primary_chunk_scores),
        "paired": document_maxima(paired_chunk_scores),
        "runtime_blend": document_maxima(blended_chunk_scores),
    }
