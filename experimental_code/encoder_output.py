from working_code.galaxy_model import create_model
import torch

model = create_model(use_pretrained=True)

print(model.get_classifier())    # the head
print(model.num_features)        # number of features from the encoder

x = torch.randn(1, 1, 224, 224)  # one fake grayscale image
features = model.forward_features(x)
print(features.shape)            # encoder output
print(model(x).shape)            # full model output