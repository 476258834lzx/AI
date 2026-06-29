import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from torch import nn
import torch
import torch.nn.functional as F
from shared.preference_utils import get_batch_logps


class DPOLoss(nn.Module):
    def __init__(self, beta: float, label_smoothing: float = 0.0):
        super().__init__()
        self.beta = beta
        self.label_smoothing = label_smoothing

    def forward(self,
                policy_chosen_logps: torch.Tensor,  # [batch]
                policy_rejected_logps: torch.Tensor,  # [batch]
                reference_chosen_logps: torch.Tensor,  # [batch]
                reference_rejected_logps: torch.Tensor):  # [batch]
        """
        输入应该是已经计算好的序列级 log probabilities
        或者如果输入是 logits，先调用 _get_batch_logps 转换
        """

        # Policy 和 Reference 的 log ratio
        policy_logratios = policy_chosen_logps - policy_rejected_logps
        reference_logratios = reference_chosen_logps - reference_rejected_logps

        # DPO 的 logits（reward margin）
        logits = self.beta * (policy_logratios - reference_logratios)

        # 数值稳定的实现: -log(sigmoid(logits)) = softplus(-logits)
        losses = F.softplus(-logits)

        if self.label_smoothing > 0:
            # Label smoothing: 混合 -log(sigmoid(logits)) 和 -log(sigmoid(-logits))
            losses = (1 - self.label_smoothing) * losses + self.label_smoothing * F.softplus(logits)

        return losses.mean()