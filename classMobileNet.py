import tensorflow as tf
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping

#------------------ DATASET LOADING ------------------#

datadir = "data"  #Load data

#Image data generators for training and validation
train = ImageDataGenerator(rescale = 1./255, validation_split = 0.2)  #Normalize and split
val = ImageDataGenerator(rescale = 1./255, validation_split= 0.2)

#Load train & validation datasets
trainData = train.flow_from_directory(
    datadir,
    target_size= (224, 224),
    class_mode= "binary",
    subset= "training")

valData = val.flow_from_directory(
    datadir,
    target_size= (224, 224),
    class_mode="binary",
    subset="validation")

#------------------ MODEL BUILDING ------------------#

#Load MobileNetV2 with top layers
baseModel = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
baseModel.trainable = True  #UnFreeze pre-trained layers, change to false for opposite

#Custom classifier on top
model = Sequential([
    baseModel,
    GlobalAveragePooling2D(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid")])  #Binary classification Phone vs PCB


#Compile model
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
              loss="binary_crossentropy",
              metrics=["accuracy"])

#Model summary
model.summary()

#------------------ TRAINING ------------------#

#Early stopping to prevent overfitting
stopEarly = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)

history = model.fit(
    trainData,
    validation_data=valData,
    epochs=20,
    callbacks=[stopEarly]
)

#------------------ VISUALIZATION ------------------#

#Plot training history
plt.figure(figsize=(8,5))
plt.plot(history.history["accuracy"], label="Accuracy", color="red")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy", color="blue")
plt.title("Model Accuracy Over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.show()


#------------------ TESTING WITH NEW IMAGE ------------------#

def predict_image(image_path):
    image = cv2.imread(image_path)  #Read image
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  #Convert to RGB
    image = cv2.resize(image, (224, 224))  #Resize
    image = image / 255.0  #Normalize
    image = np.expand_dims(image, axis=0)  #Add batch dimension

    prediction = model.predict(image)[0][0]
    
    confidence = 0.45
    thresholdGap = abs(prediction - 0.5)

    if thresholdGap < confidence:
        predictedLabel = "Unknown / Not Mobile or PCB"
    else:
        predictedLabel = "PCB" if prediction > 0.5 else "Mobile"

    print(f"Predicted Class: {predictedLabel} ({prediction:.4f})")

    plt.imshow(image[0])
    plt.title(f"Predicted: {predictedLabel}")
    plt.show()

#Test Image
predict_image(r"C:\Users\edwin\Documents\uni3Project\imageclass\testimages\pcb.webp")  #Change to diff test images


#------------------ SAVING MODEL ------------------#
#model.save("MobileNet_Classifier.h5")  #Save trained model
