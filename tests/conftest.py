"""Keep earlier-module unit tests offline and independent of module-3 storage."""

from unittest.mock import Mock

import numpy as np
import pytest

from gateway import config
from gateway.memory.attack_memory import AttackMemory


@pytest.fixture(autouse=True)
def isolate_earlier_modules(request, monkeypatch, tmp_path):
    """Explicitly mock new embeddings and disable add-ons in legacy regressions."""
    if request.path.name in {"test_module1.py", "test_module2.py"}:
        vector = np.zeros(config.EMBEDDING_DIM, dtype=np.float32)
        vector[0] = 1
        monkeypatch.setattr("gateway.pipeline.Embedder", lambda: Mock(return_value=vector))
        monkeypatch.setattr("gateway.pipeline.AttackMemory", lambda: AttackMemory(tmp_path / "memory"))
        monkeypatch.setattr(config, "ENABLE_ATTACK_MEMORY", False)
        monkeypatch.setattr(config, "ENABLE_HONEYPOT", False)
