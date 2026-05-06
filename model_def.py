import torch.nn as nn
from torchvision import models

def get_model():
    model = models.mobilenet_v3_large(weights=None)
    n_inputs = 960
    model.classifier = nn.Sequential(
        nn.Linear(n_inputs, 512),
        nn.Hardswish(inplace=True),
        nn.Dropout(p=0.5),
        nn.Linear(512, 4)
    )
    return model
