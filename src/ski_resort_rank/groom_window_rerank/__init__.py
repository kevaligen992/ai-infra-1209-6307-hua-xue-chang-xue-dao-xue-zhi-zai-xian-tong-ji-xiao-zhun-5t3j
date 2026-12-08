"""Public facade for half-open UTC grooming/wind closures, powder decay, and batch-invariant reranking."""

from .contracts import (
    BatchRerankRequest,
    ClosureWindow,
    GroomRerankResult,
    MalformedClosureNotice,
    RerankedSlopeItem,
)
from .service import GroomWindowRerankService

__all__ = [
    "BatchRerankRequest",
    "ClosureWindow",
    "GroomRerankResult",
    "MalformedClosureNotice",
    "RerankedSlopeItem",
    "GroomWindowRerankService",
]
