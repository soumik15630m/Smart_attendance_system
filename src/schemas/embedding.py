"""One input contract for enrollment and identification vectors."""

import math
from typing import Annotated

from pydantic import AfterValidator, Field


def normalize_embedding(vector: list[float]) -> list[float]:
    # Scale first: even finite float64 values may overflow a naive norm or
    # underflow when converted to pgvector's float32 representation.
    scale = max(abs(value) for value in vector)
    if scale == 0:
        raise ValueError("Face embedding must be nonzero")
    scaled = [value / scale for value in vector]
    norm = math.hypot(*scaled)
    return [value / norm for value in scaled]


Embedding = Annotated[
    list[Annotated[float, Field(allow_inf_nan=False)]],
    Field(min_length=512, max_length=512),
    AfterValidator(normalize_embedding),
]
