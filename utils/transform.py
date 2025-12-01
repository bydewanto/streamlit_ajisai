import torch
from torchvision import transforms

def preprocess_image(img):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    x = transform(img).unsqueeze(0)
    return x
