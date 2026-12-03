"""Compute standard SFT cross entropy only at supervised next-token positions."""
import torch
import torch.nn.functional as F


def selective_causal_lm_loss(hidden_states, weight, labels):
    if hidden_states.shape[:2] != labels.shape:
        raise ValueError('Selective loss requires untrimmed labels aligned with hidden states.')
    targets = labels[:, 1:]
    valid = targets != -100
    selected_hidden = hidden_states[:, :-1][valid]
    logits = F.linear(selected_hidden, weight)
    loss = F.cross_entropy(logits.float(), targets[valid])
    with torch.no_grad():
        predictions = torch.full_like(labels, -1)
        predictions[:, :-1][valid] = logits.argmax(-1)
    return loss, predictions
