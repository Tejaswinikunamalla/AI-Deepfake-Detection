import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# ===== CONFIG =====
IMG_SIZE = 224
MODEL_PATH = "."
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ===== LOAD MODEL =====
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
model.to(DEVICE)

# ===== TRANSFORMS =====
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ===== STREAMLIT UI =====
st.title("🧠 Deepfake Image Detection")
st.write("Upload an image to check whether it is **Real** or **Fake**")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(img)
        prediction = torch.argmax(output, dim=1).item()

    if prediction == 0:
        st.success("🟩 Prediction: REAL")
    else:
        st.error("🟥 Prediction: FAKE")
