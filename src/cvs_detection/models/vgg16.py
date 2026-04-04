import torchvision
import torch.nn as nn


class VGG16Model(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(VGG16Model, self).__init__()
        self.model = torchvision.models.vgg16(weights='DEFAULT' if pretrained else None)
        self.model.classifier[6] = nn.Linear(4096, num_classes)
        self.name = "VGG16Model"

    def forward(self, x):
        return self.model(x)
