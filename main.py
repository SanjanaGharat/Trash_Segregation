import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, classification_report
from PIL import Image
from tqdm import tqdm
import time

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import warnings
warnings.filterwarnings('ignore')

# Create directories
os.makedirs('data', exist_ok=True)
os.makedirs('logs', exist_ok=True)
os.makedirs('savefile', exist_ok=True)
os.makedirs('nbs', exist_ok=True)

# GPU configuration
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print("GPU configured with memory growth")
    except RuntimeError as e:
        print(e)

# Load and prepare data
train_ds = tf.keras.utils.image_dataset_from_directory(
    'data',
    labels='inferred',
    label_mode='int',
    batch_size=32,
    image_size=(224, 224),
    shuffle=True,
    validation_split=0.2,
    subset='training',
    seed=123,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    'data',
    labels='inferred',
    label_mode='int',
    image_size=(224, 224),
    shuffle=True,
    batch_size=1,
    validation_split=0.2,
    subset='validation',
    seed=123,
)

class_names = train_ds.class_names
print("\nClass names:", class_names)
num_classes = len(class_names)

# Save class names
joblib.dump(class_names, "savefile/class_names.pkl")

# Split validation into validation and test sets
val_ds, test_ds = tf.keras.utils.split_dataset(val_ds, left_size=0.5)

# Build model
inputs = tf.keras.Input(shape=(224, 224, 3))
base_model_VGG = tf.keras.applications.VGG19(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model_MBN = tf.keras.applications.MobileNetV3Large(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model_MBN.trainable = False
base_model_VGG.trainable = False

x1 = base_model_VGG(inputs, training=False)
x2 = base_model_MBN(inputs, training=False)
x_concat = tf.keras.layers.Concatenate()([x1, x2])

x = tf.keras.layers.GlobalAveragePooling2D()(x_concat)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Dense(1024, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
x = tf.keras.layers.Dropout(0.5)(x)
x = tf.keras.layers.Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))(x)
x = tf.keras.layers.Dropout(0.5)(x)
outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)

model = tf.keras.Model(inputs, outputs)

# Compile model
base_learning_rate = 0.001
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=base_learning_rate),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel Summary:")
model.summary()

# Save model architecture diagram
try:
    tf.keras.utils.plot_model(
        model,
        to_file="savefile/model_plot.png",
        show_shapes=True,
        show_layer_names=True,
        show_layer_activations=True
    )
    print("\nModel architecture saved to savefile/model_plot.png")
except Exception as e:
    print(f"\nCould not save model plot: {e}")

# Callbacks
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath='savefile/model.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.CSVLogger('logs/training_log.csv'),
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3)
]

# Train model
print("\nStarting training...")
history = model.fit(
    train_ds,
    epochs=20,
    validation_data=val_ds,
    callbacks=callbacks
)

# Evaluate on test set
print("\nEvaluating on test set...")
test_loss, test_acc = model.evaluate(test_ds)
print(f"\nTest accuracy: {test_acc:.2%}")
print(f"Test loss: {test_loss:.4f}")

# Save final model
model.save("savefile/model.keras")
print("\nModel saved to savefile/model.keras")

# Visualizations
# 1. Training History
plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title('Training History - Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.title('Training History - Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')

plt.tight_layout()
plt.savefig("logs/training_history.png")
plt.close()
print("\nTraining history plot saved to logs/training_history.png")

# 2. Confusion Matrix
print("\nGenerating confusion matrix...")
y_true = []
y_pred = []

for images, labels in test_ds:
    preds = model.predict(images, verbose=0)
    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("logs/confusion_matrix.png")
plt.close()
print("Confusion matrix saved to logs/confusion_matrix.png")

# 3. Classification Report
report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
report_df = pd.DataFrame(report).transpose()

plt.figure(figsize=(10, 6))
sns.heatmap(report_df.iloc[:-1, :3], annot=True, cmap='YlGnBu')
plt.title('Classification Report')
plt.tight_layout()
plt.savefig("logs/classification_report.png")
plt.close()
print("Classification report saved to logs/classification_report.png")

# 4. Class Distribution
class_counts = {class_names[i]: np.sum(np.array(y_true) == i) for i in range(num_classes)}

plt.figure(figsize=(10, 6))
plt.bar(class_counts.keys(), class_counts.values())
plt.title('Class Distribution in Test Set')
plt.xlabel('Class')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("logs/class_distribution.png")
plt.close()
print("Class distribution plot saved to logs/class_distribution.png")

# 5. Sample Predictions
plt.figure(figsize=(15, 10))
for i in range(9):
    plt.subplot(3, 3, i+1)
    for images, labels in test_ds.take(1):
        img = images[0].numpy().astype("uint8")
        true_label = class_names[labels[0].numpy()]
        pred = model.predict(tf.expand_dims(images[0], axis=0), verbose=0)
        pred_label = class_names[np.argmax(pred)]
        confidence = np.max(pred) * 100

        plt.imshow(img)
        plt.title(f"True: {true_label}\nPred: {pred_label} ({confidence:.1f}%)")
        plt.axis("off")

plt.tight_layout()
plt.savefig("logs/sample_predictions.png")
plt.close()
print("Sample predictions saved to logs/sample_predictions.png")

# 6. Feature Maps Visualization
def plot_feature_maps(model, img_array, layer_name, save_path=None):
    intermediate_model = tf.keras.Model(inputs=model.input,
                                      outputs=model.get_layer(layer_name).output)
    feature_maps = intermediate_model.predict(img_array)

    plt.figure(figsize=(16, 8))
    for i in range(min(8, feature_maps.shape[-1])):
        plt.subplot(2, 4, i+1)
        plt.imshow(feature_maps[0, :, :, i], cmap='viridis')
        plt.title(f"Channel {i+1}")
        plt.axis('off')
    plt.suptitle(f"Feature maps from {layer_name}", y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.close()

print("\nGenerating feature maps...")
for images, _ in test_ds.take(1):
    sample_image = images[0:1]
    plot_feature_maps(model, sample_image, 'concatenate', "logs/feature_maps.png")
    break

print("Feature maps visualization saved to logs/feature_maps.png")
print("\nAll visualizations saved in logs/ folder")

# Prediction Function
def predict_trash(image_path):
    try:
        # Load class names
        class_names = joblib.load("savefile/class_names.pkl")
        
        # Load and preprocess image
        img = Image.open(image_path).resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Load model
        model = tf.keras.models.load_model("savefile/model.keras")
        
        # Predict
        pred = model.predict(img_array, verbose=0)
        pred_class = class_names[np.argmax(pred)]
        confidence = np.max(pred) * 100
        
        # Show result
        plt.figure(figsize=(8, 8))
        plt.imshow(img)
        plt.title(f"Prediction: {pred_class}\nConfidence: {confidence:.1f}%", pad=20)
        plt.axis('off')
        plt.savefig("logs/prediction_result.png")
        plt.close()
        
        print(f"\nPrediction result: {pred_class} ({confidence:.1f}% confidence)")
        return pred_class, confidence
        
    except Exception as e:
        print(f"\nError: {str(e)}")
        return None, None

# Run prediction
predict_trash("test_image.jpg")