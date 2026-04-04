import torchvision
import torch.nn as nn


class ResNet50Model(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(ResNet50Model, self).__init__()
        self.model = torchvision.models.resnet50(weights='DEFAULT' if pretrained else None)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        self.name = "ResNet50Model"

    def forward(self, x):
        return self.model(x)
