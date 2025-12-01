import torch
import joblib

# Ajisai architecture import
from ajisai_model import AjisaiEncoder

def load_encoder(path):
    model = AjisaiEncoder()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

def load_classifier(path):
    return joblib.load(path)
