import tensorflow as tf
import os
import cv2
import imghdr
import numpy as np
from matplotlib import pyplot as plt
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dense, Flatten, Dropout
from tensorflow.keras.metrics import Precision, Recall, CategoricalAccuracy



#------------------ Removing data which is not acceptable ------------------#

#Variable for dataset
datadir = "data"

#Acceptable image file formats
imageExts = ["jpeg", "jpg", "png", "webp"]

for imageClass in os.listdir(datadir): #Loop through every folder in data directory
    classPath = os.path.join(datadir, imageClass) #Make for loop nicer
    if not os.path.isdir(classPath):
        continue  #Skip files that may exist in the root directory

    for image in os.listdir(os.path.join(classPath)): #Loop through every image in that directory
        imagePath = os.path.join(classPath, image) #Grab every image and in imagePath
        try:
            image1 = cv2.imread(imagePath) #Try to load image into opencv

            #If cv2 fails, image1 will be None
            if image1 is None:
                os.remove(imagePath)
                print(f"Invalid image file is removed {imagePath}")
                continue

            ensure = imghdr.what(imagePath) #Ensure image is one of the selected paths
            if ensure not in imageExts:
                os.remove(imagePath) #If it isn't correct path, just delete
                print(f"Image format is not in acceptable list {imagePath}")

        except Exception as e:
            print(f"There was an issue with {imagePath}")


#------------------ Loading the data ------------------#

#Builds image dataset and resizes
data = tf.keras.utils.image_dataset_from_directory("data")

#Creating a data iterator
iteratedData = data.as_numpy_iterator()
#Consecutive batches
batches = iteratedData.next()

#Class 0 - Mobile
#Class 1 - PCB
classLabels = ["Mobile", "PCB"]

#Visualisation for the data selected (Mobile, PCB)
fig = plt.figure(figsize=(20, 20)) #Create figure
ax = fig.subplots(ncols=6) #Create 6 plots (images)

for idx, img in enumerate(batches[0][:6]): #Loop until 6 different data
    ax[idx].imshow(img.astype(int)) #Establishes int data for graph
    ax[idx].set_title(classLabels[int(batches[1][idx])]) #Set title for each plot
plt.show()


#------------------ Scaling the Data ------------------#

#.map allows pipeline. This scales images to 1, cache and prefetch boosts performance
scaledData = data.map(lambda x,y:(x/255,y)).cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE) 
scaledData.as_numpy_iterator().next() #Gives access to iterator and next batch


#------------------ Split Test and Training Datasets ------------------#

totalSize = scaledData.cardinality().numpy() #.cardinality() helps get dataset size

trainSize = int(totalSize * 0.7) #70%
valSize = int(totalSize * 0.2) #20%
testSize = int(totalSize * 0.1) #10%

train = scaledData.take(trainSize)
val = scaledData.skip(trainSize).take(valSize)
test = scaledData.skip(trainSize + valSize).take(testSize)


#------------------ Start Deep Learning Model ------------------#

model = Sequential() #Establish the model
#First add Convolutional Layer and maxpool
model.add(Conv2D(16,(3,3),1, activation="relu", input_shape = (256,256,3))) #256x256 with 3 layers
model.add(MaxPooling2D())
#Second Convolutional Layer
model.add(Conv2D(32, (3,3), 1, activation="relu"))
model.add(MaxPooling2D())
#Third Convolutional Layer
model.add(Conv2D(64, (3,3), 1, activation="relu"))
model.add(MaxPooling2D())

#Flatten layer to convert 2D feature maps into a 1D vector
model.add(Flatten())
#Fully connected layers
model.add(Dense(128, activation="relu"))
model.add(Dropout(0.5))  #Drop half the neurons to prevent overfitting
model.add(Dense(1, activation="sigmoid")) #2 classes: Mobile, PCB

#Pass optimiser, specify loss, metric
model.compile(optimizer="adam",
              loss="binary_crossentropy",  #Suitable for binary classification
              metrics=["accuracy"])

#Find total params and trainable params:
#model.summary()


#--------- Training ---------#

#Tensorflow model training log
logdir = "logs"

tensorboard = tf.keras.callbacks.TensorBoard(log_dir=logdir)
history = model.fit(train, epochs=20, validation_data = val, callbacks = [tensorboard]) #.fit takes in training data, shows logs


#--------- Visualisation ---------#

#LOSS AND VALIDATION LOSS GRAPH
figure = plt.figure(figsize=(8,5)) #Setting figure size

plt.plot(history.history["loss"], color = "red", label="Loss") #Key Name
plt.plot(history.history["val_loss"], color="blue", label="Validation Loss") #Key Name

figure.suptitle("Loss over Epochs", fontsize = 14) #Title for Graph
plt.xlabel("Epochs", fontsize=10) #X-axis
plt.ylabel("Loss", fontsize=10) #Y-axis
plt.legend(loc="upper right") #Labels are top right
plt.grid(True) #Shows graph grid
plt.show()

#ACCURACY AND LOSS VALIDATION ACCURACY GRAPH
figure = plt.figure(figsize=(8,5)) #Setting figure size

plt.plot(history.history["accuracy"], color = "red", label="Accuracy") #Key Name
plt.plot(history.history["val_accuracy"], color="blue", label="Validation Accuracy") #Key Name

figure.suptitle("Accuracy over Epochs", fontsize = 14) #Title for Graph
plt.xlabel("Epochs", fontsize=10) #X-axis
plt.ylabel("Accuracy", fontsize=10) #Y-axis
plt.legend(loc="lower right") #Labels are bottom right
plt.grid(True) #Shows graph grid
plt.show()


#------------------ Evaluation Stage ------------------#

prec = Precision()
recall = Recall()
accuracy = tf.keras.metrics.BinaryAccuracy() #For binary classification

#Loop through every batch
for i in test.as_numpy_iterator():
    X, y= i #Set of images, y true value

    y_pred = model.predict(X) #Make predictions
    y_pred = (y_pred > 0.5).astype(int)  #Convert probability to 0 or 1

    #Update the metrics
    prec.update_state(y, y_pred)
    recall.update_state(y, y_pred)
    accuracy.update_state(y, y_pred)

#Print Metrics
print(f"Precision: {prec.result().numpy()}, Recall: {recall.result().numpy()}, Accuracy: {accuracy.result().numpy()}")


#------------------ Testing ML Model ------------------#

testImage = cv2.imread(r"C:\Users\edwin\Documents\uni3Project\imageclass\testimages\pcb2.jpg")
testImage = cv2.cvtColor(testImage, cv2.COLOR_BGR2RGB) #Convert the BGR colour into RGB
plt.imshow(testImage)
plt.show()

reTestImage = cv2.resize(testImage, (256,256)) #Resize the model input shape
plt.imshow(reTestImage.astype(int))
plt.show()

#Make prediction on test then normal to match input shape
y_pred = model.predict(np.expand_dims(reTestImage/255,0))
print(f"Predicted Class Probabilities: {np.round(y_pred,4)}")

#Convert probability into binary
predictedClass = 0 if y_pred>0.5 else 1
prob = y_pred[0][0]
print(f"Predicted Class Probability: {prob:.4f}")

#Threshold for Unknown
confidence = 0.45
thresholdGap = abs(prob - 0.5)

if thresholdGap < confidence:
    predictedLabel = "Unknown / Not Mobile or PCB"
else:
    predictedLabel = classLabels[1] if prob > 0.5 else classLabels[0]

print(f"Predicted Class: {predictedLabel}")

#Output message
print(f"The image is classified as a {predictedLabel}")

#Saving model so it can be loaded
#model.save("E-waste Classifier.keras") #Save the model as keras because TF prefers
