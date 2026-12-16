import torch
from torch import nn
from torchvision import models

class SkinLesionClassifier(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        # TODO: Define a small CNN or adapt a torchvision backbone.
        if pretrained:
            self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        else:
            self.backbone = models.efficientnet_b0(weights=None)

        # TODO: Define a classification head with one output per image.
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier[1] = nn.Linear(in_features,1)

    def forward(self, images):
        """Return raw logits.

        Args:
            images: float tensor with shape [B, 3, H, W].

        Returns:
            Float tensor with shape [B], including when B equals 1.
        """
        # TODO: Extract image features.
        # TODO: Apply the classification head.
        logits = self.backbone(images)

        # TODO: Return logits with the required shape.
        # Do not apply sigmoid here when using BCEWithLogitsLoss.
        return logits.squeeze(1)


def predict(model, loader, device):
    """Generate predictions.

    Returns:
          A tuple (isic_ids, probabilities) containing aligned lists.
          Each probability must be a finite number in [0, 1].
    """
    # TODO: Enable evaluation mode and disable gradient computation.
    model.eval()
    isic_ids = []
    probabilities = []

    with torch.no_grad():
        # TODO: Compute logits and convert them to probabilities.
        for load in loader:
            images = load["image"].to(device)
            logits = model(images)
            probs = torch.sigmoid(logits)

            # TODO: Preserve the association between image IDs and predictions.
            isic_ids.extend(load["isic_id"])
            probabilities.extend(probs.cpu().tolist())
    return isic_ids, probabilities