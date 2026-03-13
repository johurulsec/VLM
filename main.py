import torch
import clip
from PIL import Image

# Load model
model, preprocess = clip.load("ViT-B/32")

# Load image
image = preprocess(Image.open("image.png")).unsqueeze(0)

# Labels
labels = ["a dog", "a cat", "a car", "a man"]
# Text labels
text = clip.tokenize(labels)

# Run model
with torch.no_grad():
    image_features = model.encode_image(image)
    text_features = model.encode_text(text)

    similarity = (image_features @ text_features.T)

# Get best match
best_index = similarity.argmax().item()

print("Prediction:", labels[best_index])