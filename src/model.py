import torch
import torch.nn as nn
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

NUM_CLASSES = 4

class Classifier(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        if pretrained:
            weights = ConvNeXt_Tiny_Weights.DEFAULT
            self.backbone = convnext_tiny(weights=weights)
        else:
            self.backbone = convnext_tiny(weights=None)
        in_feats = self.backbone.classifier[2].in_features
        # Replace final layer
        self.backbone.classifier[2] = nn.Linear(in_feats, NUM_CLASSES)

    def forward(self, x):
        return self.backbone(x)
