import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import sys

# CONFIG
MODEL_PATH = "deepfake_model.pth"
IMG_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Transform
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# Load Model
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 2)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

classes = ["fake", "real"]

# Get image path
img_path = input("Enter image path: ")

# Load image
img = Image.open(img_path).convert("RGB")
img = transform(img).unsqueeze(0).to(DEVICE)

# Predict
with torch.no_grad():
    out = model(img)
    pred = out.argmax(1).item()

print("Prediction:", classes[pred])

