"""ResNet-50 feature extractor shared by the three image-based models."""
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights


def image_backbone(pretrained):
    weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
    network = resnet50(weights=weights)
    # The discarded ImageNet head must not count towards the 20 trainable tensors.
    encoder = nn.Sequential(*list(network.children())[:-1])
    for parameter in list(encoder.parameters())[:-20]:
        parameter.requires_grad_(False)
    return encoder
