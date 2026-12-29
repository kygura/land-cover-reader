"""Models. Every one ends in: feature map -> average over the image -> one linear layer.

That ending is deliberate. It makes the class activation map exact: a class score is the average,
over image regions, of that region's own score for the class.
"""
import torch
import torchvision as tv
from torch import nn


def _small_cnn():
    layers, c = [], 3
    for out in (32, 64, 128, 256):
        layers += [nn.Conv2d(c, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(), nn.MaxPool2d(2)]
        c = out
    return nn.Sequential(*layers), 256


def _pretrained(name):
    net = tv.models.get_model(name, weights="DEFAULT")
    if name.startswith("resnet"):
        return nn.Sequential(*list(net.children())[:-2]), net.fc.in_features
    channels = {"mobilenet_v3_small": 576, "mobilenet_v3_large": 960, "efficientnet_b0": 1280}[name]
    return net.features, channels


class LandCoverNet(nn.Module):
    def __init__(self, name: str, classes: int = 10, dropout: float = 0.2):
        super().__init__()
        self.features, channels = _small_cnn() if name == "small_cnn" else _pretrained(name)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(channels, classes)

    def forward(self, x):
        return self.head(self.dropout(self.features(x).mean((2, 3))))

    def with_map(self, x):
        """Scores plus the score each image region gives each class."""
        f = self.features(x)
        cam = torch.einsum("bchw,kc->bkhw", f, self.head.weight) + self.head.bias.view(1, -1, 1, 1)
        return cam.mean((2, 3)), cam
