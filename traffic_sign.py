import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
import cv2
import tensorflow as tf
from PIL import Image
import os
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from keras.models import Sequential, load_model
from keras.layers import Conv2D, MaxPool2D, Dense, Flatten, Dropout

data = []
labels = []
classes = 43
cur_path = os.getcwd()

# Récupération des images et de leurs étiquettes
for i in range(classes):
    path = os.path.join(cur_path, 'train', str(i))
    if not os.path.exists(path):
        print(f"Attention : Le dossier {path} n'existe pas")
        continue
    images = os.listdir(path)

    for a in images:
        try:
            image = Image.open(os.path.join(path, a))
            image = image.resize((30,30))
            image = np.array(image)
            data.append(image)
            labels.append(i)
        except Exception as e:
            print(f"Erreur lors du chargement de l'image {a}: {e}")

# Conversion des listes en tableaux numpy
data = np.array(data)
labels = np.array(labels)

print(f"Shape des données : {data.shape}, Shape des labels : {labels.shape}")

# Division en ensembles d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)

print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

# Conversion des labels en one-hot encoding
y_train = to_categorical(y_train, 43)
y_test = to_categorical(y_test, 43)

# Construction du modèle
model = Sequential()
model.add(Conv2D(filters=32, kernel_size=(5,5), activation='relu', input_shape=X_train.shape[1:]))
model.add(Conv2D(filters=32, kernel_size=(5,5), activation='relu'))
model.add(MaxPool2D(pool_size=(2, 2)))
model.add(Dropout(rate=0.25))
model.add(Conv2D(filters=64, kernel_size=(3, 3), activation='relu'))
model.add(Conv2D(filters=64, kernel_size=(3, 3), activation='relu'))
model.add(MaxPool2D(pool_size=(2, 2)))
model.add(Dropout(rate=0.25))
model.add(Flatten())
model.add(Dense(256, activation='relu'))
model.add(Dropout(rate=0.5))
model.add(Dense(43, activation='softmax'))

# Compilation du modèle
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Affichage du résumé du modèle
model.summary()

epochs = 15
history = model.fit(X_train, y_train, batch_size=32, epochs=epochs, validation_data=(X_test, y_test))

# Sauvegarde du modèle avec le bon nom
model.save("traffic_classifier.h5")  # Changé de my_model.h5 à traffic_classifier.h5
print("Modèle sauvegardé sous 'traffic_classifier.h5'")

# Graphiques de précision
plt.figure(0)
plt.plot(history.history['accuracy'], label='Précision entraînement')
plt.plot(history.history['val_accuracy'], label='Précision validation')
plt.title('Précision du modèle')
plt.xlabel('Époques')
plt.ylabel('Précision')
plt.legend()
plt.show()

plt.figure(1)
plt.plot(history.history['loss'], label='Perte entraînement')
plt.plot(history.history['val_loss'], label='Perte validation')
plt.title('Perte du modèle')
plt.xlabel('Époques')
plt.ylabel('Perte')
plt.legend()
plt.show()

# Test sur le dataset de test
y_test_df = pd.read_csv('Test.csv')
labels_test = y_test_df["ClassId"].values
imgs_test = y_test_df["Path"].values

data_test = []
for img in imgs_test:
    try:
        image = Image.open(img)
        image = image.resize((30,30))
        data_test.append(np.array(image))
    except Exception as e:
        print(f"Erreur avec l'image {img}: {e}")

X_test_data = np.array(data_test)

# Prédiction (méthode mise à jour)
predictions = model.predict(X_test_data)
predicted_classes = np.argmax(predictions, axis=1)

# Calcul de la précision
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(labels_test, predicted_classes)
print(f"Précision sur le dataset de test : {accuracy * 100:.2f}%")