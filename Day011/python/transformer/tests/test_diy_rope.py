"""Unit tests for the DIY RoPE (Rotary Position Embedding) module."""
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from diy_rope import precompute_freqs_cis, apply_rotary_emb, reshape_for_broadcast


class TestPrecomputeFreqsCis:
    def test_output_shape(self):
        freqs = precompute_freqs_cis(dim=32, end=20)
        assert freqs.shape == (20, 16)  # end x (dim//2)

    def test_output_shape_different_dim(self):
        freqs = precompute_freqs_cis(dim=64, end=10)
        assert freqs.shape == (10, 32)

    def test_output_is_complex(self):
        freqs = precompute_freqs_cis(dim=32, end=20)
        assert freqs.is_complex()

    def test_unit_modulus(self):
        freqs = precompute_freqs_cis(dim=32, end=20)
        magnitudes = freqs.abs()
        assert torch.allclose(magnitudes, torch.ones_like(magnitudes), atol=1e-5)

    def test_first_row_angles(self):
        freqs = precompute_freqs_cis(dim=4, end=3)
        # t=0: angles are all 0, so freqs[0] should be 1+0j
        assert torch.allclose(freqs[0].real, torch.ones(2), atol=1e-5)
        assert torch.allclose(freqs[0].imag, torch.zeros(2), atol=1e-5)


class TestReshapeForBroadcast:
    def test_output_shape(self):
        freqs = precompute_freqs_cis(dim=32, end=20)
        x = torch.randn(1, 10, 2, 16)  # complex view shape
        result = reshape_for_broadcast(freqs, x)
        assert result.shape[0] == 1
        assert result.shape[1] == 10

    def test_truncates_to_seq_len(self):
        freqs = precompute_freqs_cis(dim=32, end=20)
        x = torch.randn(1, 5, 2, 16)
        result = reshape_for_broadcast(freqs, x)
        assert result.shape[1] == 5


class TestApplyRotaryEmb:
    def test_output_shape(self):
        freqs = precompute_freqs_cis(dim=32, end=20)
        xq = torch.randn(1, 20, 1, 32)  # NSHV  (N=1, S=20, H=1, V=32)
        xq_out = apply_rotary_emb(xq, freqs)
        assert xq_out.shape == xq.shape

    def test_output_dtype_matches_input(self):
        freqs = precompute_freqs_cis(dim=32, end=10)
        xq = torch.randn(1, 10, 1, 32)
        xq_out = apply_rotary_emb(xq, freqs)
        assert xq_out.dtype == xq.dtype

    def test_zero_input_stays_zero(self):
        freqs = precompute_freqs_cis(dim=8, end=5)
        xq = torch.zeros(1, 5, 1, 8)
        xq_out = apply_rotary_emb(xq, freqs)
        assert torch.allclose(xq_out, torch.zeros_like(xq_out), atol=1e-6)

    def test_preserves_norm(self):
        freqs = precompute_freqs_cis(dim=32, end=10)
        xq = torch.randn(1, 10, 1, 32)
        xq_out = apply_rotary_emb(xq, freqs)
        # Rotation should preserve vector norms (approximately)
        input_norms = xq.float().norm(dim=-1)
        output_norms = xq_out.float().norm(dim=-1)
        assert torch.allclose(input_norms, output_norms, atol=1e-4)

    def test_odd_dim_raises(self):
        freqs = precompute_freqs_cis(dim=8, end=5)
        xq = torch.randn(1, 5, 1, 7)  # odd last dim
        with pytest.raises(AssertionError):
            apply_rotary_emb(xq, freqs)

    def test_batch_independence(self):
        freqs = precompute_freqs_cis(dim=8, end=5)
        xq1 = torch.randn(1, 5, 1, 8)
        xq2 = torch.randn(1, 5, 1, 8)
        xq_batch = torch.cat([xq1, xq2], dim=0)

        out_batch = apply_rotary_emb(xq_batch, freqs)
        out1 = apply_rotary_emb(xq1, freqs)
        out2 = apply_rotary_emb(xq2, freqs)

        assert torch.allclose(out_batch[0], out1[0], atol=1e-5)
        assert torch.allclose(out_batch[1], out2[0], atol=1e-5)
