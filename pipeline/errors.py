"""Core pipeline exception types shared across layers without circular imports."""
from __future__ import annotations


class GenerationReadinessError(ValueError):
    """Raised when storyboard, materials, or runtime contracts are not ready for generation."""
