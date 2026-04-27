"""Image transforms for different model families."""

from torchvision import transforms


def get_resnet_transform(training: bool = False) -> transforms.Compose:
    """Standard ImageNet-normalised transform for ResNet."""
    base = [
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ]
    if training:
        base = [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
        ]
    return transforms.Compose(
        base
        + [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def get_clip_transform(image_size: int = 224) -> transforms.Compose:
    """CLIP-style preprocessing (used when model.preprocess is unavailable)."""
    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.48145466, 0.4578275, 0.40821073],
                std=[0.26862954, 0.26130258, 0.27577711],
            ),
        ]
    )
