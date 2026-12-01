"""Stdlib runner for the preserved F44 attention candidate's original checks.

Set PYTHONPATH to the isolated candidate's python directory. AMAGO and Torch
remain runtime dependencies; pytest is not required or installed by this suite.
"""

import math
import unittest

import torch

from amago.nets.transformer import SelfAttention
from pokemon_metamon_runtime.attention import F44Attention


def reference(qkv):
    # Independent explicit scores/softmax/value computation, one query at a time.
    q, k, v = qkv.to(torch.bfloat16).float().unbind(2)
    result = []
    for index in range(q.shape[1]):
        start = max(0, index - 96)
        scores = torch.einsum('bhd,bshd->bhs', q[:, index], k[:, start:index + 1])
        weights = (scores / math.sqrt(q.shape[-1])).softmax(-1)
        result.append(torch.einsum('bhs,bshd->bhd', weights, v[:, start:index + 1]))
    return torch.stack(result, dim=1).to(torch.bfloat16)


class AttentionTests(unittest.TestCase):
    def assert_attention_close(self, actual, expected):
        self.assertEqual(actual.dtype, torch.bfloat16)
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.008)

    def test_prefix_and_incremental_against_explicit_reference(self):
        for length in (1, 96, 97, 98, 103):
            with self.subTest(length=length):
                torch.manual_seed(length)
                qkv = torch.randn(2, length, 3, 2, 5)
                attention = F44Attention(dropout=0.2).eval()
                expected = reference(qkv)
                self.assert_attention_close(attention(qkv), expected)
                keys = torch.full((2, length + 5, 2, 5), float('nan'), dtype=torch.bfloat16)
                values = keys.clone()
                for index in range(length):
                    cursors = torch.full((2,), index, dtype=torch.int32)
                    before = cursors.clone()
                    actual = attention(qkv[:, index:index + 1], keys, values, cursors)
                    self.assert_attention_close(actual, expected[:, index:index + 1])
                    self.assertTrue(torch.equal(cursors, before))
                torch.testing.assert_close(keys[:, :length], qkv[:, :, 1].bfloat16())
                torch.testing.assert_close(values[:, :length], qkv[:, :, 2].bfloat16())
                self.assertTrue(torch.isnan(keys[:, length:]).all().item())

    def test_exact_window_boundary(self):
        # Uniform attention makes the presence/absence of key zero unambiguous.
        qkv = torch.zeros(1, 98, 3, 1, 1)
        qkv[:, 0, 2] = 97
        result = F44Attention().eval()(qkv)
        self.assertEqual(result[0, 96, 0, 0].item(), 1)  # Includes key zero.
        self.assertEqual(result[0, 97, 0, 0].item(), 0)  # Excludes key zero.

    def test_mixed_lengths_and_poisoned_unused_cache(self):
        torch.manual_seed(9)
        full = torch.randn(3, 105, 3, 2, 4)
        cursors = torch.tensor([0, 96, 101])
        keys = torch.full((3, 110, 2, 4), float('nan'), dtype=torch.bfloat16)
        values = keys.clone()
        for row, cursor in enumerate(cursors.tolist()):
            keys[row, :cursor] = full[row, :cursor, 1].bfloat16()
            values[row, :cursor] = full[row, :cursor, 2].bfloat16()
            # Also poison obsolete entries left of the live window.
            keys[row, :max(0, cursor - 96)] = float('nan')
            values[row, :max(0, cursor - 96)] = float('nan')
        current = full[torch.arange(3), cursors].unsqueeze(1)
        before = cursors.clone()
        actual = F44Attention().eval()(current, keys, values, cursors)
        for row, cursor in enumerate(cursors.tolist()):
            with self.subTest(row=row, cursor=cursor):
                expected = reference(full[row:row + 1, :cursor + 1])[:, -1:]
                self.assert_attention_close(actual[row:row + 1], expected)
                self.assertTrue(torch.isnan(keys[row, cursor + 1:]).all().item())
        self.assertTrue(torch.equal(cursors, before))

    def test_rejections_and_state_dict(self):
        attention = F44Attention()
        self.assertIsInstance(attention, SelfAttention)
        self.assertFalse(attention.state_dict())
        qkv = torch.zeros(1, 1, 3, 1, 2)
        with self.assertRaisesRegex(ValueError, 'eval'):
            attention(qkv)
        attention.eval()
        for kwargs in ({'causal': False}, {'window_size': (-1, -1)}, {'dropout': -1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    F44Attention(**kwargs)
        keys = torch.zeros(1, 2, 1, 2, dtype=torch.bfloat16)
        cursors = torch.zeros(1, dtype=torch.int64)
        args = [keys, keys.clone(), cursors]
        for bits in range(1, 7):
            with self.subTest(partial_cache_bits=bits):
                partial = [value if bits & (1 << i) else None for i, value in enumerate(args)]
                with self.assertRaisesRegex(ValueError, 'all three'):
                    attention(qkv, *partial)
        for index, invalid in enumerate((qkv.squeeze(0), qkv.long(), qkv[:, :0], qkv[:, :, :2])):
            with self.subTest(invalid_qkv=index):
                with self.assertRaises(ValueError):
                    attention(invalid)
        invalid_caches = (
            (qkv.expand(1, 2, 3, 1, 2), *args),
            (qkv, keys.float(), args[1], cursors),
            (qkv, keys, args[1], torch.tensor([-1])),
            (qkv, keys, args[1], torch.tensor([2])),
            (qkv, keys, args[1], cursors.float()),
            (qkv, keys, args[1][:, :1], cursors),
        )
        for index, (packed, k, v, lengths) in enumerate(invalid_caches):
            with self.subTest(invalid_cache=index):
                with self.assertRaises(ValueError):
                    attention(packed, k, v, lengths)
        self.assertFalse(attention.state_dict())


if __name__ == '__main__':
    unittest.main(verbosity=2)
