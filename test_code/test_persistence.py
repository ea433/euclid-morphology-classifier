import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working_code"))

import torch
from working_code.galaxy_model import create_model, save_model, load_model

for use_pretrained, size in [(False, 128), (True, 224)]:
    model = create_model(use_pretrained=use_pretrained)
    model.eval()

    images = torch.randn(4, 1, size, size)      # 4 fake grayscale images
    with torch.no_grad():
        before = model(images)

    save_model(model, "test_model.pt", use_pretrained)
    reloaded = load_model("test_model.pt")
    with torch.no_grad():
        after = reloaded(images)

    name = "ConvNeXt-Nano" if use_pretrained else "Prototype CNN"
    print(f"{name}: identical predictions after reload = {torch.equal(before, after)}")