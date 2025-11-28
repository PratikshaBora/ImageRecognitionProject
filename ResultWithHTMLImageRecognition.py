import os
import json
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model # type: ignore

# Load mapping
with open("action_labels.json", "r") as f:
    action_to_onehot_label = json.load(f)

# Reverse dictionary: index → action name
index_to_action = {tuple(v).index(1): k for k, v in action_to_onehot_label.items()}

# Config
IMAGE_HEIGHT = 144
IMAGE_WIDTH = 176

def preprocess_image(image_path):
    img = Image.open(image_path).resize((IMAGE_HEIGHT, IMAGE_WIDTH))
    img_np = np.asarray(img) / 255.0
    img_np = np.expand_dims(img_np, axis=0)  # Shape: (1, 144, 176, 3)
    return img_np

# Load model
model_path = "weizmann_3dcnn_model_20251107_133402.h5"
model = load_model(model_path)

def predict_action(image_path, model, index_to_action):
    input_image = preprocess_image(image_path)
    prediction = model.predict(input_image)
    predicted_index = np.argmax(prediction)
    predicted_action = index_to_action[predicted_index]
    return predicted_action

# Path of action directory
path = "E:/BhadugaleSir/3d cnn weizmann/ImageRecognitionProject/actions"
folderList = os.listdir(path)

# Collect results
results = []
for action_name in folderList:
    action_folder_path = os.path.join(path, action_name)
    img_list = sorted(os.listdir(action_folder_path))

    for img_name in img_list:
        full_img_path = os.path.join(action_folder_path, img_name)
        predicted_action = predict_action(full_img_path, model, index_to_action)
        results.append((full_img_path, action_name, predicted_action))

# Build HTML
html_start = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Action Recognition Results</title>
<style>
  body { font-family: Arial, sans-serif; margin: 24px; }
  table { border-collapse: collapse; width: 100%; }
  th, td { border: 1px solid #ddd; padding: 10px; text-align: center; }
  th { background: #f5f5f5; }
  tr:nth-child(even) { background: #fafafa; }
  img { height: 120px; border-radius: 6px; }
  .ok { color: green; font-weight: bold; }
  .miss { color: red; font-weight: bold; }
</style>
</head>
<body>
<h2>Action Recognition Results</h2>
<table>
  <thead>
    <tr>
      <th>Image</th>
      <th>Actual Action</th>
      <th>Predicted Action</th>
      <th>Status</th>
    </tr>
  </thead>
  <tbody>
"""

html_end = """
  </tbody>
</table>
</body>
</html>
"""

# Write rows
with open("results.html", "w", encoding="utf-8") as f:
    f.write(html_start)
    for img_path, actual, predicted in results:
        status_class = "ok" if actual == predicted else "miss"
        status_text = "Correct" if actual == predicted else "Mismatch"
        f.write(f"""
    <tr>
      <td><img src="{img_path}" alt="{os.path.basename(img_path)}"></td>
      <td>{actual}</td>
      <td>{predicted}</td>
      <td class="{status_class}">{status_text}</td>
    </tr>
""")
    f.write(html_end)

print("✅ Results saved to results.html")