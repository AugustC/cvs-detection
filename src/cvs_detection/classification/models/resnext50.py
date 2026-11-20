import torchvision
import torch.nn as nn


class ResNeXt50Model(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(ResNeXt50Model, self).__init__()
        self.model = torchvision.models.resnext50_32x4d(weights='DEFAULT' if pretrained else None)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        self.name = "ResNeXt50Model"

    def forward(self, x):
        return self.model(x)
