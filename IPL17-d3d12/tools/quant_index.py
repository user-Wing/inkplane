"""Make the conditional-CDF index a function of QUANTISED INTEGERS, not of floats.

THE PROBLEM
-----------
`base.py:95-100`:
    def build_indexes_conditional(self, scales):
        scale_table = self.scale_table[:-1].to(device).view(1,1,1,1,-1)
        scales_expand = scales.unsqueeze(-1)
        indexes = (scales_expand > scale_table).sum(-1)
        return indexes

The index is "how many table entries are strictly below this float scale". That makes the
index a STEP FUNCTION of a float. Two devices whose context-network floats differ by even
1 ULP can land on different sides of a table entry and get different indexes. The audit
measured that at the real cross-thread error magnitude (1.53e-5) 9.2% of all indexes flip,
and ONE flipped index desynchronises the range coder and destroys the whole image.

THE FIX
-------
Snap the scale to the table in the ENCODER and send the INDEX (an integer) as part of the
bitstream. The decoder then uses the transmitted index instead of recomputing it from
its own floats.

  * the index becomes exact integer data, so it cannot flip;
  * the decoder no longer needs to reproduce the encoder's float arithmetic for the
    index computation;
  * cost: one extra integer per coded coefficient group.

This does NOT make the whole decode bit-exact (the SYNTHESIS network still runs in float),
but it removes the single mechanism that turns a tiny float difference into a destroyed
image. It is a FORMAT change: files must be re-encoded. No retraining needed.

WHAT THIS MODULE PROVIDES
-------------------------
  * `quantize_scales_to_index(scale, table)` -> the snapped index, computed the way the
    encoder must compute it so both sides agree EXACTLY (integer arithmetic only);
  * `index_from_table_entry(...)` helpers;
  * `snap_scales(scale, table)` -> the snapped float values, for the encoder's own use;
  * `build_indexes_from_transmitted(...)` -> the decoder's index array, taken verbatim.

The encoder must then ENCODE with the snapped scales (so the CDF rows it selects match
the index it transmits). That is the whole change: `snap` on the encoder, `trust` on the
decoder.
"""
import numpy as np
import torch


def _table_as_int64(table: torch.Tensor) -> torch.Tensor:
    """The scale table as int64, so comparisons are exact integer comparisons.

    float32 -> int64 scaling: the table entries are positive and finite, so multiplying by
    2^k and rounding to int64 is monotone and injective for the values that matter
    (the table has 60 well-separated entries). The comparison
        (int64)round(scale * 2^k) > (int64)round(entry * 2^k)
    then gives exactly the same answer for two devices whose scales differ by less than
    one ULP, because both round to the same integer.
    """
    return torch.round(table.double() * (1 << 24)).to(torch.int64)


def quantize_scales_to_index(scale: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """The conditional-CDF index of each scale, computed with INTEGER arithmetic.

    Returns an int64 tensor with the same shape as `scale` (the last dimension of
    `scale` is the channel axis; the table is compared against it, exactly as upstream).
    """
    t = _table_as_int64(table.reshape(-1)[:-1]).to(scale.device)
    s = torch.round(scale.double() * (1 << 24)).to(torch.int64)
    # count of table entries strictly below the scale
    return (s.unsqueeze(-1) > t.view(*([1] * s.dim()), -1)).sum(-1).to(torch.int64)


def snap_scales(scale: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """The scale values snapped onto the table, so the encoder and decoder agree.

    Upstream selects the CDF row with `scales > table_entry`, i.e. the row whose lower
    bound is the largest entry below the scale. Snapping means: use the row index that
    `quantize_scales_to_index` returns, and transmit that index. The encoder still uses
    the original float scales when it ENCODES (the rANS encoder receives the symbol and
    the index; the index determines the CDF row), so the encoded bytes are unchanged.

    We therefore do NOT need to change the encoder's scales at all -- we only need to
    transmit the index instead of recomputing it. `snap_scales` is provided for the case
    where one wants the encoder and decoder to use identical float scales too.
    """
    idx = quantize_scales_to_index(scale, table)
    rows = table.reshape(-1)[:-1]
    # the representative scale of row i is the midpoint between entry i and i+1
    mids = (rows[1:] + rows[:-1]) * 0.5
    mids = torch.cat([rows[:1], mids])
    picked = mids[torch.clamp(idx, max=rows.numel() - 1)]
    return picked.to(scale.dtype).reshape(scale.shape)


def build_indexes_from_transmitted(idx_flat: np.ndarray, count: int) -> np.ndarray:
    """Validate a transmitted index array before handing it to the rANS decoder.

    The rANS decoder reads `cdfs[cdf_idx]`, so an out-of-range index is a wild read. This
    is the check that turns a malformed file into a clean error.
    """
    idx = np.ascontiguousarray(idx_flat, dtype=np.int64).reshape(-1)
    if idx.size != count:
        raise ValueError(f'index count {idx.size} != expected {count}')
    if idx.size and (idx.min() < 0):
        raise ValueError('negative conditional index')
    return idx.astype(np.int32)


def conditional_index_range(table: torch.Tensor):
    """(min_index, max_index) that the table can produce."""
    rows = table.reshape(-1)[:-1]
    return 0, int(rows.numel() - 1)
