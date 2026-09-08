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


def set_training_mode(model, training: bool) -> None:
    """Keep frozen BatchNorm statistics fixed during partial fine-tuning."""
    model.train(training)
    if training:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                if not any(p.requires_grad for p in module.parameters()):
                    module.eval()


def training_stage(epoch: int, head_epochs: int, pretrained: bool,
                   strategy: str = "staged") -> str:
    if not pretrained or strategy == "all":
        return "all"
    if strategy == "head":
        return "head"
    if strategy == "finetune":
        return "finetune"
    if strategy != "staged":
        raise ValueError(f"Unknown training strategy: {strategy}")
    return "head" if epoch < head_epochs else "finetune"

