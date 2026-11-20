import torchvision
import torch.nn as nn
import torch


class ResNeSt50Model(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
        super(ResNeSt50Model, self).__init__()
        self.model = torch.hub.load('zhanghang1989/ResNeSt', 'resnest50', pretrained=pretrained)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        self.model.avgpool = nn.AdaptiveAvgPool2d(output_size=(1,1))
        self.name = "ResNeSt50Model"

    def forward(self, x):
        return self.model(x)
