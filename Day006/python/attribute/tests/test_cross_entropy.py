"""Unit tests for the custom CrossEntropyLoss (CE) module."""
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from CrossEntropyLoss import CE


class TestCE:
    def test_output_is_scalar(self):
        ce = CE()
        y = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        p = torch.tensor([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]])
        loss = ce(y, p)
        assert loss.dim() == 0  # scalar

    def test_perfect_prediction_low_loss(self):
        ce = CE()
        y = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        p = torch.tensor([[0.99, 0.01], [0.01, 0.99]])
        loss = ce(y, p)
        assert loss.item() < 0.1

    def test_bad_prediction_high_loss(self):
        ce = CE()
        y = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        p = torch.tensor([[0.01, 0.99], [0.99, 0.01]])
        loss_bad = ce(y, p)

        p_good = torch.tensor([[0.99, 0.01], [0.01, 0.99]])
        loss_good = ce(y, p_good)

        assert loss_bad.item() > loss_good.item()

    def test_loss_nonnegative(self):
        ce = CE()
        y = torch.tensor([[1.0, 0.0]])
        p = torch.tensor([[0.5, 0.5]])
        loss = ce(y, p)
        assert loss.item() >= 0

    def test_gradient_flows(self):
        ce = CE()
        y = torch.tensor([[1.0, 0.0]])
        p = torch.tensor([[0.7, 0.3]], requires_grad=True)
        loss = ce(y, p)
        loss.backward()
        assert p.grad is not None
