"""ImageNet fine-tuning for e-CALLISTO solar spectrograms."""

from torch import nn
from torch.nn import functional as F
from torchvision.models import EfficientNet_B0_Weights, ResNet18_Weights, efficientnet_b0, resnet18


class SolarTransferClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, feature_count: int, classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(feature_count, classes))

    def forward(self, grayscale):
        # Keep frequency and time orientation while matching the pretrained
        # backbone's expected RGB normalization.
        pixels = F.interpolate(grayscale, size=(128, 128), mode="bilinear", align_corners=False)
        mean = pixels.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = pixels.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        return self.head(self.backbone((pixels - mean) / std))


def fine_resnet18(classes: int, *, pretrained: bool = False) -> SolarTransferClassifier:
    backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    features = backbone.fc.in_features
    backbone.fc = nn.Identity()
    return SolarTransferClassifier(backbone, features, classes)


def fine_efficientnet_b0(classes: int, *, pretrained: bool = False) -> SolarTransferClassifier:
    backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    features = backbone.classifier[-1].in_features
    backbone.classifier = nn.Identity()
    return SolarTransferClassifier(backbone, features, classes)


TRANSFER_ARCHITECTURES = {"resnet18-finetuned": fine_resnet18, "efficientnet-b0-finetuned": fine_efficientnet_b0}
