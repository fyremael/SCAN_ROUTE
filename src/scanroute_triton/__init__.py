"""Experimental Triton-oriented backend adapters.

The implementation is designed to run safely even when Triton is not
installed, using torch fallbacks for correctness and benchmarking.
"""

from .histogram import TRITON_AVAILABLE, compare_histogram_timings, histogram_counts
from .schedule import build_schedule_triton

__all__ = [
    "TRITON_AVAILABLE",
    "histogram_counts",
    "compare_histogram_timings",
    "build_schedule_triton",
]
