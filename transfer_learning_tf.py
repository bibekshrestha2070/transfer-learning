# -------------------------------
# Transfer Learning with ResNet50
# -------------------------------

# %% 
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing import image
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import numpy as np
import json
import matplotlib.pyplot as plt
import os
# -------------------------------
# 1. Dataset Setup
# -------------------------------

# %% 
data_dir = "animals" 

for cls in os.listdir(data_dir):
    print(cls, len(os.listdir(os.path.join(data_dir, cls))))

img_size = (224, 224)
batch_size = 32

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,         # 80% train, 20% validation
    horizontal_flip=True,
    rotation_range=15,
    zoom_range=0.1
)

train_generator = train_datagen.flow_from_directory(
    data_dir,
    target_size=img_size,
    batch_size=batch_size,
    subset='training',
    class_mode='categorical'
)

val_generator = train_datagen.flow_from_directory(
    data_dir,
    target_size=img_size,
    batch_size=batch_size,
    subset='validation',
    class_mode='categorical'
)

# Save class indices for consistent prediction
with open('class_indices.json', 'w') as f:
    json.dump(train_generator.class_indices, f)
print("Class indices saved:", train_generator.class_indices)


# -------------------------------
# 2. Load ResNet50 Base Model
# -------------------------------

# %% 

base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224,224,3))

# Freeze base layers
for layer in base_model.layers:
    layer.trainable = False

# Add custom classifier
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(train_generator.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# -------------------------------
# 3. Compile Model
# -------------------------------
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -------------------------------
# 4. Train Model
# -------------------------------

callbacks = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
    ModelCheckpoint('resnet50_pets.h5', save_best_only=True)
]

history = model.fit(
    train_generator,
    epochs=5, # Change to higher for better training
    validation_data=val_generator,
    callbacks=callbacks
)

# -------------------------------
# 5. Save Model
# -------------------------------
model.save('resnet50_pets.h5')
print("Model saved as resnet50_pets.h5")

# -------------------------------
# 6. Function to plot accuracy and loss
# -------------------------------

# %%
def plot_training_history(history, metric_type="both"):

    if metric_type not in ["accuracy", "loss", "both"]:
        raise ValueError("metric_type must be 'accuracy', 'loss', or 'both'")


    if metric_type in ["accuracy", "both"]:
        plt.figure()
        plt.plot(history.history['accuracy'], label='Train Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.title('Model Accuracy')
        plt.show()


    if metric_type in ["loss", "both"]:
        plt.figure()
        plt.plot(history.history['loss'], label='Train Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.title('Model Loss')
        plt.show()
      
# %%
plot_training_history(history=history)

# -------------------------------
# 7. Predict and plot function
# -------------------------------

#%%
# Class indices for decoding predictions
with open('class_indices.json', 'r') as f:
    class_indices = {v: k for k, v in json.load(f).items()}

def predict_image(model,img_path):
    img = image.load_img(img_path, target_size=(224,224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)  # must match training preprocessing
    preds = model.predict(x)
    for idx, prob in enumerate(preds[0]):
        print(f"{class_indices[idx]}: {prob:.4f}")
    predicted_class = np.argmax(preds[0])
    return class_indices[predicted_class]

def plot_predicted_image(model,img_path):
    plt.imshow(image.load_img(img_path))
    plt.title("Predicted: " + predict_image(model, img_path))
    plt.axis('off')
    plt.show()

# Load saved model
# %% 

new_model = tf.keras.models.load_model('resnet50_pets.h5')

# Example prediction
test_image_path = 'predict_image/panda.jpg'
print("Predicted class:", predict_image(new_model, test_image_path))

# %%

plot_predicted_image(new_model, test_image_path)


# %%
for layer in base_model.layers[:-30]:  # Keep most layers frozen
    layer.trainable = False
for layer in base_model.layers[-30:]:  # Unfreeze last 30 layers
    layer.trainable = True

model.compile(
    optimizer=Adam(learning_rate=1e-5),  # Lower LR for fine-tuning
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks_finetune = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
    ModelCheckpoint('resnet50_pets_finetuned.h5', save_best_only=True)
]

history1 = model.fit(
    train_generator,
    epochs=5,
    validation_data=val_generator,
    callbacks=callbacks_finetune
)

# -------------------------------
# Save Final Model
# -------------------------------
model.save('resnet50_pets_finetuned.h5')
print("Model saved as resnet50_pets_finetuned.h5")

# %%
plot_training_history(history=history1)

# %% 

fine_tuned_model = tf.keras.models.load_model('resnet50_pets_finetuned.h5')

# Example prediction
test_image_path = 'predict_image/panda.png'
print("Predicted class:", predict_image(fine_tuned_model, test_image_path))

# %%

plot_predicted_image(fine_tuned_model, test_image_path)
# %%
