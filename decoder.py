"""Original CTC prefix beam search and character n-gram decoder."""
import math
import json
from collections import defaultdict, Counter
from functools import lru_cache
from pathlib import Path
import numpy as np


def make_decoders(vocabulary, language_model_path):
    id_to_char = {i: c for c, i in vocabulary.items()}
    NUM_CLASSES = len(vocabulary)
    BLANK_ID = vocabulary["<blank>"]
    NEG_INF = float("-inf")
    data = json.loads(Path(language_model_path).read_text(encoding="utf-8"))
    NGRAM_ORDER = int(data["order"])
    if NGRAM_ORDER != 4:
        raise ValueError("Expected a character 4-gram model")
    ngram_counts = defaultdict(Counter)
    for item in data["contexts"]:
        ngram_counts[tuple(item["context"])] = Counter({int(k): int(v) for k, v in item["counts"].items()})

    def log_add(a, b):

        if a == NEG_INF:
            return b

        if b == NEG_INF:
            return a

        return max(a, b) + math.log1p(
            math.exp(-abs(a - b))
        )


    def prefix_beam_search(
        log_probs,
        beam_width=10,
        top_k=8
    ):

        # Prefix: (blank score, non-blank score)
        beams = {
            (): (0.0, NEG_INF)
        }

        for frame in log_probs:

            next_beams = {}

            candidates = np.argsort(frame)[-top_k:].tolist()

            if BLANK_ID not in candidates:
                candidates.append(BLANK_ID)

            for prefix, (pb, pnb) in beams.items():

                total = log_add(pb, pnb)

                for token in candidates:

                    score = float(frame[token])

                    if token == BLANK_ID:

                        nb, nnb = next_beams.get(
                            prefix,
                            (NEG_INF, NEG_INF)
                        )

                        next_beams[prefix] = (
                            log_add(nb, total + score),
                            nnb
                        )

                        continue

                    new_prefix = prefix + (token,)

                    if prefix and token == prefix[-1]:

                        nb, nnb = next_beams.get(
                            prefix,
                            (NEG_INF, NEG_INF)
                        )

                        next_beams[prefix] = (
                            nb,
                            log_add(nnb, pnb + score)
                        )

                        nb, nnb = next_beams.get(
                            new_prefix,
                            (NEG_INF, NEG_INF)
                        )

                        next_beams[new_prefix] = (
                            nb,
                            log_add(nnb, pb + score)
                        )

                    else:

                        nb, nnb = next_beams.get(
                            new_prefix,
                            (NEG_INF, NEG_INF)
                        )

                        next_beams[new_prefix] = (
                            nb,
                            log_add(nnb, total + score)
                        )

            ranked = sorted(
                next_beams.items(),
                key=lambda item: log_add(*item[1]),
                reverse=True
            )

            beams = dict(ranked[:beam_width])

        best_prefix = max(
            beams,
            key=lambda prefix: log_add(*beams[prefix])
        )

        text = "".join(
            id_to_char[token]
            for token in best_prefix
        )

        return " ".join(
            text.replace("<unk>", "�").split()
        )


    @lru_cache(maxsize=200000)
    def language_log_prob(context, token):

        context = tuple(
            context[-(NGRAM_ORDER - 1):]
        )

        if not context:

            counts = ngram_counts[()]

            probability = (
                counts[token] + 0.1
            ) / (
                sum(counts.values())
                + 0.1 * (NUM_CLASSES - 1)
            )

            return math.log(probability)

        counts = ngram_counts.get(context)

        lower_probability = math.exp(
            language_log_prob(context[1:], token)
        )

        if not counts:
            return math.log(lower_probability)

        total = sum(counts.values())

        probability = (
            counts[token] + 5 * lower_probability
        ) / (total + 5)

        return math.log(probability)


    def beam_search_with_lm(
        log_probs,
        beam_width=10,
        top_k=8,
        lm_weight=0.3
    ):

        beams = {
            (): (0.0, NEG_INF)
        }

        for frame in log_probs:

            next_beams = {}

            candidates = np.argsort(
                frame
            )[-top_k:].tolist()

            if BLANK_ID not in candidates:
                candidates.append(BLANK_ID)

            for prefix, (pb, pnb) in beams.items():

                total = log_add(pb, pnb)

                for token in candidates:

                    score = float(frame[token])

                    if token == BLANK_ID:

                        nb, nnb = next_beams.get(
                            prefix,
                            (NEG_INF, NEG_INF)
                        )

                        next_beams[prefix] = (
                            log_add(nb, total + score),
                            nnb
                        )

                        continue

                    new_prefix = prefix + (token,)

                    context = prefix[-3:]

                    lm_score = (
                        lm_weight
                        * language_log_prob(
                            context,
                            token
                        )
                    )

                    if prefix and token == prefix[-1]:

                        nb, nnb = next_beams.get(
                            prefix,
                            (NEG_INF, NEG_INF)
                        )

                        next_beams[prefix] = (
                            nb,
                            log_add(nnb, pnb + score)
                        )

                        nb, nnb = next_beams.get(
                            new_prefix,
                            (NEG_INF, NEG_INF)
                        )

                        next_beams[new_prefix] = (
                            nb,
                            log_add(
                                nnb,
                                pb + score + lm_score
                            )
                        )

                    else:

                        nb, nnb = next_beams.get(
                            new_prefix,
                            (NEG_INF, NEG_INF)
                        )

                        next_beams[new_prefix] = (
                            nb,
                            log_add(
                                nnb,
                                total + score + lm_score
                            )
                        )

            ranked = sorted(
                next_beams.items(),
                key=lambda item: log_add(*item[1]),
                reverse=True
            )

            beams = dict(ranked[:beam_width])

        best_prefix = max(
            beams,
            key=lambda prefix: log_add(*beams[prefix])
        )

        text = "".join(
            id_to_char[token]
            for token in best_prefix
        )

        return " ".join(
            text.replace("<unk>", "�").split()
        )

    return prefix_beam_search, beam_search_with_lm
