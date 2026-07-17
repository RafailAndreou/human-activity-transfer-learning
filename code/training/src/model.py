from __future__ import annotations

import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def create_model(classes: int = 51, pretrained: bool = True):
    model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, classes)
    return model


def configure_trainable(model, stage: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    if stage == "head":
        modules = (model.fc,)
    elif stage == "finetune":
        modules = (model.layer4, model.fc)
    elif stage == "all":
        modules = (model,)
    else:
        raise ValueError(f"Unknown training stage: {stage}")
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = True

