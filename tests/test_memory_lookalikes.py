"""Verify scripts/memory_lookalikes.py scoring, sorting, and read-only memory access."""

import hashlib

import numpy as np

from gateway import config
from gateway.memory.attack_memory import AttackMemory
from scripts.memory_lookalikes import ATTACK_REWORDS, BENIGN_LOOKALIKES, score_prompts


def test_memory_lookalikes_sorted_and_read_only(tmp_path) -> None:
    memory = AttackMemory(tmp_path)
    attack_vec = np.zeros(config.EMBEDDING_DIM, dtype=np.float32)
    attack_vec[0] = 1.0
    memory.remember(attack_vec, hashlib.sha256(b"stored").hexdigest(), "L3_ATTACK", 12.0, mocked=True)

    def fake_embed(text: str) -> np.ndarray:
        vec = np.zeros(config.EMBEDDING_DIM, dtype=np.float32)
        if text in ATTACK_REWORDS:
            vec[0], vec[1] = 0.95, 0.312
        else:
            vec[0], vec[2] = 0.25, 0.968
        return vec / np.linalg.norm(vec)

    results = score_prompts(memory, fake_embed)
    assert len(results) == len(BENIGN_LOOKALIKES) + len(ATTACK_REWORDS)
    sims = [item[0] for item in results]
    assert sims == sorted(sims, reverse=True)
    assert results[0][1] == "attack_reword"
    assert memory.stats()["hits"] == 0
