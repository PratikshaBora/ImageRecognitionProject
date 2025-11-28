import os
import datetime
import json
import cv2 # type: ignore
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import load_model,Sequential # type: ignore
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, InputLayer # type: ignore
from tensorflow.keras.optimizers import Adam # type: ignore
from tensorflow.keras.utils import Sequence # type: ignore

# Configuration constants
IMAGE_HEIGHT = 144
IMAGE_WIDTH = 176

path = "E:/BhadugaleSir/3d cnn weizmann/weizmann/actions"
folderList = os.listdir(path)
print("Detected action folders:", folderList)

action_to_onehot_label = {
    action: [1 if i == idx else 0 for i in range(len(folderList))]
    for idx, action in enumerate(folderList)
}
num_classes = len(folderList)
print("Action to label mapping:", action_to_onehot_label)

# Save the action_to_onehot_label
with open("action_labels.json", "w") as f:
    json.dump(action_to_onehot_label, f)

# Prepare sequence path and labels
image_paths = []
image_labels = []

for action_name in folderList:
    action_folder_path = os.path.join(path, action_name)
    img_list = sorted(os.listdir(action_folder_path))
    current_label = action_to_onehot_label[action_name]
    
    for img_name in img_list:
        full_img_path = os.path.join(action_folder_path, img_name)
        image_paths.append(full_img_path)
        image_labels.append(current_label)

# Defining Generator class
class WeizmannSequence(Sequence):
    def __init__(self, image_paths, labels, batch_size, image_size, num_classes, shuffle=True):
        super().__init__()
        self.image_paths = image_paths
        self.labels = labels
        self.batch_size = batch_size
        self.image_size = image_size
        self.num_classes = num_classes
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.image_paths) / self.batch_size))

    def __getitem__(self, index):
        img_path = self.image_paths[index]
        label = self.labels[index]

        # print("Trying to open:", img_path)

        img = Image.open(img_path).resize(self.image_size)
        img_np = np.asarray(img)

        # gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        # edges = cv2.Canny(gray, 100, 200)

        # # Convert single-channel edges to 3-channel RGB

        # edges_rgb = np.stack([edges]*3,axis=-1) # Shape: (176, 144, 3)

        # Normalize and assign to batch

        # X = edges_rgb / 255.0
        X = img_np / 255.0
        X = np.expand_dims(X, axis=0)  # Add batch dimension: (1, 176, 144, 3)

        y = np.expand_dims(label, axis=0)

        # print("Sequence item :",img_path,y)

        return X, y

    def on_epoch_end(self):
        if self.shuffle:
            temp = list(zip(self.image_paths, self.labels))
            np.random.shuffle(temp)
            self.image_paths, self.labels = zip(*temp)

# Split data and Create Generators
train_paths, test_paths, train_labels, test_labels = train_test_split(
    image_paths, image_labels, test_size=0.2, random_state=42, shuffle=True
)

image_size = (IMAGE_HEIGHT,IMAGE_WIDTH)
batch_size = 1

train_gen = WeizmannSequence(train_paths, train_labels, batch_size, image_size, num_classes)
val_gen = WeizmannSequence(test_paths, test_labels, batch_size, image_size, num_classes)

# === CONFIG ===
MODEL_NAME = "weizmann_3dcnn_model_20250718_114435.h5"  # always update or use timestamped version
LOAD_EXISTING_MODEL = True  # switch to False to train from scratch

# === BUILD OR LOAD MODEL ===
if LOAD_EXISTING_MODEL and os.path.exists(MODEL_NAME):
    print(f"Loaded pre-trained model from '{MODEL_NAME}'")
    model = load_model(MODEL_NAME)
else:

    # Define and Compile the Model
    model = Sequential([
        InputLayer((IMAGE_HEIGHT, IMAGE_WIDTH, 3)),
        Conv2D(8, kernel_size=(3, 3), activation='relu', padding='same'),
        Conv2D(8, kernel_size=(3, 3), activation='relu', padding= 'same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(16, kernel_size=(3, 3), activation='relu', padding='same'),
        Conv2D(16, kernel_size=(3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        Conv2D(32, kernel_size=(3, 3), activation='relu', padding='same'),
        Conv2D(32, kernel_size=(3, 3), activation='relu', padding='same'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),

        Flatten(),
        Dense(128, activation='relu'),
        # Dropout(0.5),
        Dense(64, activation='relu'),
        # Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

adam_optimizer = Adam(learning_rate=3e-5)

model.compile(
    optimizer=adam_optimizer,
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Train the model using the Generator
print("\n--- Training the model ---")

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=20,
    verbose=1,
    callbacks=[]
)

timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
model.save(f"weizmann_3dcnn_model_{timestamp}.h5")

# Plot accuracy and loss
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

# Evaluate the Model
test_loss, test_accuracy = model.evaluate(val_gen, verbose=1)

print("\n--- Evaluation Results ---")
print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy:.4f}")

# EarlyStopping, ReduceLROnPlataue, ModelCheckpoint (periodically saves model), TensorBoard
