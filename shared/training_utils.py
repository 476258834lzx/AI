import os
import torch


def get_device():
    """Return the best available torch device (CUDA or CPU).

    Replaces the repeated pattern:
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_weights(model, weights_path, device=None):
    """Load model weights from a file if it exists.

    Replaces the repeated pattern:
        if os.path.exists(path):
            model.load_state_dict(torch.load(path))

    Returns True if weights were loaded, False otherwise.
    """
    if os.path.exists(weights_path):
        if device is not None:
            model.load_state_dict(torch.load(weights_path, map_location=device))
        else:
            model.load_state_dict(torch.load(weights_path))
        return True
    return False


def save_weights(model, weights_path):
    """Save model weights to a file, creating directories if needed.

    Replaces the repeated pattern:
        torch.save(model.state_dict(), path)
    """
    os.makedirs(os.path.dirname(weights_path), exist_ok=True)
    torch.save(model.state_dict(), weights_path)


def compute_accuracy(predictions, labels):
    """Compute classification accuracy from predictions and labels.

    Replaces the repeated pattern:
        predict_tags = torch.argmax(output, dim=1)
        acc = (predict_tags == labels).sum().item() / len(labels)
    """
    if predictions.dim() > 1:
        predictions = torch.argmax(predictions, dim=1)
    if labels.dim() > 1:
        labels = torch.argmax(labels, dim=1)
    return (predictions == labels).sum().item() / len(labels)
