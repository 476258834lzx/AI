import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Soft Dice Loss for segmentation tasks.

    Used by UNet and U2Net training pipelines.
    """

    def __init__(self, weight=None):
        super(SoftDiceLoss, self).__init__()
        self.weight = weight

    def forward(self, logits, targets):
        preds = F.softmax(logits, dim=1)
        num_classes = preds.shape[1]
        target_clamp = torch.clamp(targets.long(), 0, num_classes - 1)

        one_hot_target = F.one_hot(target_clamp, num_classes=num_classes)
        total_loss = 0.0
        smooth = 1
        for i in range(num_classes):
            pred = preds[:, i]
            target = one_hot_target[..., i]

            pred = pred.reshape(pred.shape[0], -1)
            target = target.reshape(target.shape[0], -1)

            num = torch.sum(torch.mul(pred, target), dim=1) * 2 + smooth
            den = torch.sum(pred.pow(2) + target.pow(2), dim=1) + smooth

            dice_loss = 1 - num / den
            if self.weight is not None:
                dice_loss *= self.weight[i]
            total_loss += dice_loss

        total_loss = total_loss / num_classes
        return total_loss.sum()


class SegFocalLoss(nn.Module):
    """Focal Loss for segmentation tasks.

    Used by UNet, U2Net, and YOLOV3 training pipelines.
    """

    def __init__(self, gamma=2, weight=None, ignore_index=255, device=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.ignore_index = ignore_index
        self.device = device
        self.ce_fn = nn.CrossEntropyLoss(
            weight=self.weight, ignore_index=self.ignore_index, reduction='none'
        )

    def forward(self, input, target):
        logpt = -self.ce_fn(input, target)
        if self.device is not None:
            logpt = torch.minimum(logpt, torch.tensor(3.5).to(self.device))
        else:
            logpt = torch.minimum(logpt, torch.tensor(3.5))
        pt = torch.exp(logpt)
        loss = -((1 - pt) ** self.gamma) * logpt
        return loss.mean()


class SegmentationLosses(nn.Module):
    """Combined Focal + Dice loss for segmentation.

    Used by UNet and U2Net training pipelines.
    """

    def __init__(self, criterion_weight=None, ignore_lb=255):
        super(SegmentationLosses, self).__init__()
        self.ignore_lb = ignore_lb
        self.focal = SegFocalLoss(weight=criterion_weight)
        self.dice = SoftDiceLoss(weight=criterion_weight)

    def forward(self, logits, targets):
        focal_loss = self.focal(logits, targets)
        dice_loss = self.dice(logits, targets)
        return focal_loss + dice_loss


class FocalLoss(nn.Module):
    """General-purpose Focal Loss supporting both CE and BCE modes.

    Used by YOLOV3 training pipeline.
    """

    def __init__(self, gamma=2, weight=None, ignore_index=255, is_BCE=False, device=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.ignore_index = ignore_index
        self.device = device
        if is_BCE:
            self.ce_fn = nn.BCEWithLogitsLoss(weight=self.weight, reduction='none')
        else:
            self.ce_fn = nn.CrossEntropyLoss(weight=self.weight, reduction='none')

    def forward(self, input, target):
        logpt = -self.ce_fn(input, target)
        if self.device is not None:
            logpt = torch.minimum(logpt, torch.tensor(3.5).to(self.device))
        else:
            logpt = torch.minimum(logpt, torch.tensor(3.5))
        pt = torch.exp(logpt)
        loss = -((1 - pt) ** self.gamma) * logpt
        return loss.mean()
