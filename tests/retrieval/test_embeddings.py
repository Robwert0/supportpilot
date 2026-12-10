import numpy as np
import pytest
import torch
from sentence_transformers import SentenceTransformer


@pytest.mark.network
def test_embeddings_are_unit_vectors_that_rank_related_text_higher() -> None:
    model_name = "ibm-granite/granite-embedding-small-english-r2"
    model = SentenceTransformer(
        model_name,
        device="cpu",
        model_kwargs={
            "torch_dtype": torch.float32,
        },
    )
    v = model.encode(
        [
            "my card hasn't arrived yet",
            "When will my new card arrive?",
            "How do i change my PIN?",
        ],
        normalize_embeddings=True,
    )
    assert v.shape == (3, 384)
    assert np.isfinite(v).all()
    assert v[0] @ v[1] > v[0] @ v[2]
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
