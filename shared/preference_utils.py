import torch
import torch.nn.functional as F


def get_batch_logps(logits, labels, attention_mask=None):
    """Compute per-sequence average log probabilities.

    Shared by DPO and IPO loss implementations.

    Args:
        logits: model output logits, shape [batch, seq_len, vocab_size]
        labels: target token ids, shape [batch, seq_len]
        attention_mask: optional mask, shape [batch, seq_len].
            If None, tokens with label == -100 are treated as padding.

    Returns:
        Tensor of shape [batch] with per-sequence log probabilities.
    """
    log_probs = F.log_softmax(logits, dim=-1)

    per_token_logps = torch.gather(
        log_probs,
        dim=-1,
        index=labels.unsqueeze(-1)
    ).squeeze(-1)

    if attention_mask is not None:
        per_token_logps = per_token_logps * attention_mask
        return per_token_logps.sum(dim=-1)

    loss_mask = (labels != -100).float()
    return (per_token_logps * loss_mask).sum(-1) / loss_mask.sum(-1).clamp(min=1)
