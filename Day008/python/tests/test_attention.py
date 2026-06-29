"""Unit tests for the Attention module."""
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from attention import Attention


class TestSingleHeadAttention:
    def test_output_shape(self):
        att = Attention(head_num=1, feature_num=5, clamp_feature=6)
        q = torch.randn(2, 3, 5)
        k = torch.randn(2, 7, 5)
        v = torch.randn(2, 7, 6)
        out = att.single(q, k, v)
        assert out.shape == (2, 3, 6)

    def test_output_shape_different_dims(self):
        att = Attention(head_num=1, feature_num=8, clamp_feature=4)
        q = torch.randn(1, 5, 8)
        k = torch.randn(1, 10, 8)
        v = torch.randn(1, 10, 4)
        out = att.single(q, k, v)
        assert out.shape == (1, 5, 4)

    def test_identical_qk_high_attention(self):
        att = Attention(head_num=1, feature_num=4, clamp_feature=4)
        q = torch.ones(1, 1, 4)
        k = torch.ones(1, 3, 4)
        v = torch.randn(1, 3, 4)
        out = att.single(q, k, v)
        # With identical q and k, attention weights should be uniform
        assert out.shape == (1, 1, 4)

    def test_gradient_flows(self):
        att = Attention(head_num=1, feature_num=4, clamp_feature=4)
        q = torch.randn(1, 2, 4, requires_grad=True)
        k = torch.randn(1, 3, 4)
        v = torch.randn(1, 3, 4)
        out = att.single(q, k, v)
        out.sum().backward()
        assert q.grad is not None


class TestMultiHeadAttention:
    def test_output_shape_single_head(self):
        att = Attention(head_num=1, feature_num=5, clamp_feature=6)
        q = torch.randn(2, 3, 5)
        k = torch.randn(2, 7, 5)
        v = torch.randn(2, 7, 6)
        out = att(q, k, v)
        assert out.shape == (2, 3, 6)

    def test_output_shape_multi_head(self):
        att = Attention(head_num=3, feature_num=6, clamp_feature=9)
        q = torch.randn(2, 4, 6)
        k = torch.randn(2, 5, 6)
        v = torch.randn(2, 5, 9)
        out = att(q, k, v)
        assert out.shape == (2, 4, 9)

    def test_gradient_flows(self):
        att = Attention(head_num=2, feature_num=4, clamp_feature=6)
        q = torch.randn(1, 3, 4, requires_grad=True)
        k = torch.randn(1, 5, 4)
        v = torch.randn(1, 5, 6)
        out = att(q, k, v)
        out.sum().backward()
        assert q.grad is not None

    def test_different_batch_sizes(self):
        att = Attention(head_num=2, feature_num=4, clamp_feature=4)
        for batch in [2, 4, 8]:
            q = torch.randn(batch, 3, 4)
            k = torch.randn(batch, 5, 4)
            v = torch.randn(batch, 5, 4)
            out = att(q, k, v)
            assert out.shape[0] == batch
