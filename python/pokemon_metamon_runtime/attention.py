"""Inference-only F44 replacement for AMAGO FlashAttention.

Matches the superkazam (96, 0) causal graph and native BF16 QKV quantization.
SDPA runs in float32 (including on CPU), then returns BF16: this is a numerical
variant, not GPU FlashAttention bit parity. Cache rolling and sequence-length
advancement remain entirely AMAGO's responsibility.
"""

import torch
from torch.nn import functional as F
from amago.nets.transformer import SelfAttention


class F44Attention(SelfAttention):
    """Parameter-free attention with 96 left neighbors and the current token.

    Nonzero configured dropout is accepted for native constructor compatibility;
    eval disables it. Every training call is rejected, including without caches.
    Caches must use native BF16 storage; all three cache arguments are required.
    """

    def __init__(self, causal=True, dropout=0.0, window_size=(96, 0)):
        if causal is not True or tuple(window_size) != (96, 0):
            raise ValueError("F44 requires causal=True and window_size=(96, 0)")
        if not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be in [0, 1]")
        super().__init__(causal=causal, dropout=dropout)
        self.window_size = (96, 0)

    def forward(self, qkv, key_cache=None, val_cache=None, cache_seqlens=None):
        if self.training:
            raise ValueError("F44 attention requires eval mode")
        if self.causal is not True or self.window_size != (96, 0):
            raise ValueError("F44 requires causal attention with window (96, 0)")
        if (not isinstance(qkv, torch.Tensor) or qkv.ndim != 5
                or qkv.shape[2] != 3 or not qkv.is_floating_point()
                or any(d == 0 for d in qkv.shape)):
            raise ValueError("qkv must be floating [B, L, 3, H, D] with nonempty axes")
        supplied = [x is not None for x in (key_cache, val_cache, cache_seqlens)]
        if any(supplied) and not all(supplied):
            raise ValueError("supply all three cache arguments or none")
        b, length, _, heads, dim = qkv.shape
        if all(supplied):
            if length != 1:
                raise ValueError("cached attention requires L=1")
            for cache in (key_cache, val_cache):
                if (not isinstance(cache, torch.Tensor) or cache.ndim != 4
                        or cache.shape[0] != b or cache.shape[2:] != (heads, dim)
                        or cache.dtype != torch.bfloat16 or cache.device != qkv.device):
                    raise ValueError("caches must be BF16 [B, capacity, H, D] on qkv device")
            if key_cache.shape != val_cache.shape:
                raise ValueError("key and value cache shapes must match")
            if (not isinstance(cache_seqlens, torch.Tensor)
                    or cache_seqlens.shape != (b,)
                    or cache_seqlens.dtype not in (torch.int32, torch.int64)
                    or cache_seqlens.device != qkv.device):
                raise ValueError("cache_seqlens must be int32/int64 [B] on qkv device")
            if ((cache_seqlens < 0) | (cache_seqlens >= key_cache.shape[1])).any():
                raise ValueError("cache write index outside capacity; AMAGO must roll caches")
        q, k, v = qkv.to(torch.bfloat16).unbind(2)
        if not any(supplied):
            positions = torch.arange(length, device=qkv.device)
            distance = positions[:, None] - positions[None, :]
            mask = (distance >= 0) & (distance <= 96)
            return self._attend(q, k, v, mask)

        rows = torch.arange(b, device=qkv.device)
        key_cache[rows, cache_seqlens.long()] = k[:, 0]
        val_cache[rows, cache_seqlens.long()] = v[:, 0]
        # Slice each row before SDPA: masked NaN values can still poison matmuls.
        outputs = []
        for row in range(b):
            end = int(cache_seqlens[row]) + 1
            start = max(0, end - 97)
            outputs.append(self._attend(q[row:row + 1],
                                       key_cache[row:row + 1, start:end],
                                       val_cache[row:row + 1, start:end]))
        return torch.cat(outputs, dim=0)

    @staticmethod
    def _attend(q, k, v, mask=None):
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2).float(), k.transpose(1, 2).float(),
            v.transpose(1, 2).float(), attn_mask=mask, dropout_p=0.0,
        )
        return out.transpose(1, 2).to(torch.bfloat16)
