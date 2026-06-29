"""Unit tests for the CNN NetV1 module."""
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from net import NetV1


class TestNetV1:
    def test_output_shape(self):
        net = NetV1()
        x = torch.randn(1, 1, 28, 28)
        out = net(x)
        assert out.shape == (1, 10)

    def test_batch_output_shape(self):
        net = NetV1()
        x = torch.randn(4, 1, 28, 28)
        out = net(x)
        assert out.shape == (4, 10)

    def test_output_sums_to_one(self):
        net = NetV1()
        x = torch.randn(2, 1, 28, 28)
        out = net(x)
        sums = out.sum(dim=1)
        assert torch.allclose(sums, torch.ones(2), atol=1e-5)

    def test_output_nonnegative(self):
        net = NetV1()
        x = torch.randn(1, 1, 28, 28)
        out = net(x)
        assert (out >= 0).all()

    def test_gradient_flows(self):
        net = NetV1()
        x = torch.randn(1, 1, 28, 28, requires_grad=True)
        out = net(x)
        out.sum().backward()
        assert x.grad is not None

    def test_parameter_count(self):
        net = NetV1()
        total_params = sum(p.numel() for p in net.parameters())
        assert total_params > 0
