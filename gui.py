import tkinter as tk
from tkinter import filedialog
from tkinter import *
from PIL import ImageTk, Image
import numpy as np
from keras.models import load_model

# Chargement du modèle
try:
    model = load_model('traffic_classifier.h5')
    print("Modèle chargé avec succès !")
    print(f"Shape d'entrée attendue : {model.input_shape}")
except Exception as e:
    print(f"Erreur de chargement du modèle : {e}")
    exit()

# Dictionnaire des classes (43 classes de panneaux)
classes = {
    0: 'Speed limit (20km/h)',
    1: 'Speed limit (30km/h)',      
    2: 'Speed limit (50km/h)',       
    3: 'Speed limit (60km/h)',      
    4: 'Speed limit (70km/h)',    
    5: 'Speed limit (80km/h)',      
    6: 'End of speed limit (80km/h)',     
    7: 'Speed limit (100km/h)',    
    8: 'Speed limit (120km/h)',     
    9: 'No passing',   
    10: 'No passing veh over 3.5 tons',     
    11: 'Right-of-way at intersection',     
    12: 'Priority road',    
    13: 'Yield',     
    14: 'Stop',       
    15: 'No vehicles',       
    16: 'Veh > 3.5 tons prohibited',       
    17: 'No entry',       
    18: 'General caution',     
    19: 'Dangerous curve left',      
    20: 'Dangerous curve right',   
    21: 'Double curve',      
    22: 'Bumpy road',     
    23: 'Slippery road',       
    24: 'Road narrows on the right',  
    25: 'Road work',    
    26: 'Traffic signals',      
    27: 'Pedestrians',     
    28: 'Children crossing',     
    29: 'Bicycles crossing',       
    30: 'Beware of ice/snow',
    31: 'Wild animals crossing',      
    32: 'End speed + passing limits',      
    33: 'Turn right ahead',     
    34: 'Turn left ahead',       
    35: 'Ahead only',      
    36: 'Go straight or right',      
    37: 'Go straight or left',      
    38: 'Keep right',     
    39: 'Keep left',      
    40: 'Roundabout mandatory',     
    41: 'End of no passing',      
    42: 'End no passing veh > 3.5 tons' 
}

# Interface graphique
top = tk.Tk()
top.geometry('800x600')
top.title('Classification des panneaux de signalisation')
top.configure(background='#CDCDCD')

label = Label(top, background='#CDCDCD', font=('arial', 15, 'bold'))
sign_image = Label(top)

def classify(file_path):
    try:
        # Chargement et prétraitement de l'image
        image = Image.open(file_path)
        
        # Conversion en RGB si nécessaire
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Redimensionnement à 30x30 (taille attendue par le modèle)
        image = image.resize((30, 30))
        
        # Conversion en tableau numpy
        image_array = np.array(image)
        
        # Normalisation (optionnelle - dépend de l'entraînement)
        # image_array = image_array / 255.0
        
        # Ajout de la dimension batch
        image_array = np.expand_dims(image_array, axis=0)
        
        print(f"Shape de l'image : {image_array.shape}")
        
        # Prédiction
        predictions = model.predict(image_array)
        predicted_class = np.argmax(predictions, axis=1)[0]
        confidence = np.max(predictions) * 100
        
        # Récupération du nom du panneau
        sign_name = classes.get(predicted_class, "Panneau inconnu")
        
        print(f"Classe prédite : {predicted_class}, Panneau : {sign_name}, Confiance : {confidence:.2f}%")
        
        # Mise à jour de l'étiquette
        label.configure(foreground='#011638', text=f"{sign_name}\nConfiance : {confidence:.2f}%")
        
    except Exception as e:
        print(f"Erreur lors de la classification : {e}")
        label.configure(foreground='red', text=f"Erreur : {str(e)}")

def show_classify_button(file_path):
    classify_b = Button(top, text="Classifier l'image", 
                       command=lambda: classify(file_path),
                       padx=10, pady=5)
    classify_b.configure(background='#364156', foreground='white', 
                        font=('arial', 10, 'bold'))
    classify_b.place(relx=0.79, rely=0.46)

def upload_image():
    try:
        file_path = filedialog.askopenfilename(
            filetypes=[("Fichiers image", "*.jpg *.jpeg *.png *.bmp *.gif")]
        )
        if not file_path:
            return
            
        uploaded = Image.open(file_path)
        # Redimensionnement pour l'affichage
        uploaded.thumbnail(((top.winfo_width()/2.25), (top.winfo_height()/2.25)))
        im = ImageTk.PhotoImage(uploaded)
        
        sign_image.configure(image=im)
        sign_image.image = im
        label.configure(text='')
        show_classify_button(file_path)
    except Exception as e:
        print(f"Erreur lors du téléchargement : {e}")

# Bouton de téléchargement
upload = Button(top, text="Télécharger une image", command=upload_image, 
                padx=10, pady=5)
upload.configure(background='#364156', foreground='white', 
                font=('arial', 10, 'bold'))

upload.pack(side=BOTTOM, pady=50)
sign_image.pack(side=BOTTOM, expand=True)
label.pack(side=BOTTOM, expand=True)

heading = Label(top, text="Reconnaissance des panneaux de signalisation", 
                pady=20, font=('arial', 20, 'bold'))
heading.configure(background='#CDCDCD', foreground='#364156')
heading.pack()

top.mainloop()