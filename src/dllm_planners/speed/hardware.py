"""Accelerator peaks as data with their source, and a roofline helper (Kim et al. 2510.04146 §2
p. 3; Peng et al. 2510.18480 §4.2.4 Eq. 1-2 p. 6). Peaks are the vendor's, not measured by us."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Hardware:
    name: str
    peak_flops_s: float  # dense BF16 Tensor Core FLOP/s (no 2:4 sparsity)
    peak_flops_sparse_s: float  # the vendor's headline BF16 figure "with sparsity"
    mem_bandwidth_bytes_s: float
    memory_bytes: float
    source_url: str
    source_quote: str
    read_on: str

    @property
    def ridge_flops_per_byte(self) -> float:
        """Arithmetic intensity where the bandwidth roof meets the compute roof (Peng Eq. 2)."""
        return self.peak_flops_s / self.mem_bandwidth_bytes_s


L4 = Hardware(
    name="NVIDIA L4",
    peak_flops_s=121e12,
    peak_flops_sparse_s=242e12,
    mem_bandwidth_bytes_s=300e9,
    memory_bytes=24e9,
    source_url="https://www.nvidia.com/en-us/data-center/l4/",
    source_quote=(
        'BFLOAT16 Tensor Core "242 teraFLOPS*"; "* Shown with sparsity. Specifications are '
        'one-half lower without sparsity."; GPU memory "24GB"; GPU memory bandwidth "300GB/s"'
    ),
    read_on="2026-11-02",
)


def roofline_flops_s(ai: float, hw: Hardware) -> float:
    """Attainable FLOP/s at arithmetic intensity `ai` (FLOP/byte): min(peak, ai * bandwidth)."""
    if ai < 0:
        raise ValueError(f"arithmetic intensity must be >= 0, got {ai}")
    return min(hw.peak_flops_s, ai * hw.mem_bandwidth_bytes_s)


def bound(ai: float, hw: Hardware) -> Literal["memory", "compute"]:
    """Which roof limits a workload of intensity `ai` (below the ridge: memory)."""
    return "memory" if ai < hw.ridge_flops_per_byte else "compute"


def roofline_time_s(*, flops: float, bytes_moved: float, hw: Hardware) -> float:
    """Lower bound on the time of one workload: max(compute time, memory time) at the peaks.
    A floor, not a prediction: real kernels reach a fraction of either peak."""
    return max(flops / hw.peak_flops_s, bytes_moved / hw.mem_bandwidth_bytes_s)
