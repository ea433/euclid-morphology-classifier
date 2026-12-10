import torch
from torch import nn
from pathlib import Path
import timm

class GalaxyCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # First convolutional block
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            # Second convolutional block
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # Classification layer
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 32 * 32, 3)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def create_model(use_pretrained=False, use_colour=False):
    if use_pretrained:
        name = ("hf_hub:mwalmsley/zoobot-encoder-convnext_nano" if use_colour
                else "hf_hub:mwalmsley/zoobot-encoder-greyscale-convnext_nano")
        channels = 3 if use_colour else 1
        return timm.create_model(name, pretrained=True, num_classes=3, in_chans=channels,
                                 pretrained_cfg_overlay=dict(input_size=(channels, 224, 224)))
    return GalaxyCNN()


def save_model(model, path, use_pretrained, use_colour=False):
    """Save the model's learned weights to a file (FR7)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "use_pretrained": use_pretrained,
                "use_colour": use_colour}, path)
    print(f"Model saved to {path}")


def load_model(path, device="cpu"):
    """Rebuild the model and load the saved weights into it (FR7)."""
    checkpoint = torch.load(path, map_location=device)
    model = create_model(use_pretrained=checkpoint["use_pretrained"], 
                         use_colour=checkpoint.get("use_colour", False))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()   # evaluation mode, for predictions
    return model


if __name__ == "__main__":
    # Test the prototype CNN
    model = create_model(use_pretrained=False)
    test_images = torch.randn(32, 1, 128, 128)
    output = model(test_images)

    print("Prototype CNN")
    print("Input shape:", test_images.shape)
    print("Output shape:", output.shape)
    print("First galaxy scores:", output[0])

    # Test the pretrained Zoobot model
    model = create_model(use_pretrained=True)
    test_images = torch.randn(32, 1, 224, 224)
    output = model(test_images)

    print("\nPretrained Zoobot model")
    print("Input shape:", test_images.shape)
    print("Output shape:", output.shape)
    print("First galaxy scores:", output[0])