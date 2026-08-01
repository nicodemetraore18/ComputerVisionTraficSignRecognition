# test_gui.py - Version simplifiée pour tester
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("📌 Chargement du modèle...")

# Essayer de charger le modèle avec différentes méthodes
try:
    from keras.models import load_model
    model = load_model('traffic_classifier.h5', compile=False)
    print("✅ Modèle chargé avec succès !")
except Exception as e:
    print(f"❌ Erreur de chargement: {e}")
    print("💡 Solution: Installez TensorFlow 2.10.0")
    print("   pip install tensorflow==2.10.0")
    exit()

# Dictionnaire des panneaux (43 classes)
signs = {
    0: 'Limite 20 km/h', 1: 'Limite 30 km/h', 2: 'Limite 50 km/h',
    3: 'Limite 60 km/h', 4: 'Limite 70 km/h', 5: 'Limite 80 km/h',
    6: 'Fin limite 80', 7: 'Limite 100 km/h', 8: 'Limite 120 km/h',
    9: 'Interdiction dépasser', 10: 'Interdiction camions',
    11: 'Priorité intersection', 12: 'Route prioritaire',
    13: 'Cédez le passage', 14: 'Stop', 15: 'Interdiction véhicules',
    16: 'Interdiction camions', 17: 'Interdiction entrer',
    18: 'Attention', 19: 'Virage gauche', 20: 'Virage droit',
    21: 'Virage double', 22: 'Route bosselée', 23: 'Route glissante',
    24: 'Route rétrécit', 25: 'Travaux', 26: 'Feux',
    27: 'Piétons', 28: 'Enfants', 29: 'Vélos',
    30: 'Glace/neige', 31: 'Animaux sauvages',
    32: 'Fin limites', 33: 'Tourner à droite',
    34: 'Tourner à gauche', 35: 'Tout droit',
    36: 'Tout droit ou droite', 37: 'Tout droit ou gauche',
    38: 'Tenir droite', 39: 'Tenir gauche',
    40: 'Rond-point', 41: 'Fin interdiction dépasser',
    42: 'Fin interdiction camions'
}

# Interface graphique
window = tk.Tk()
window.title("Reconnaissance de panneaux")
window.geometry("500x500")
window.configure(bg='#f0f0f0')

label_result = tk.Label(window, text="Choisissez une image", 
                        font=('Arial', 14), bg='#f0f0f0')
label_result.pack(pady=20)

image_label = tk.Label(window, bg='#f0f0f0')
image_label.pack(pady=10)

def classify_image():
    try:
        # Ouvrir la boîte de dialogue pour choisir une image
        file_path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png")]
        )
        if not file_path:
            return
            
        # Afficher l'image choisie
        img = Image.open(file_path)
        img_display = img.resize((200, 200))
        photo = ImageTk.PhotoImage(img_display)
        image_label.config(image=photo)
        image_label.image = photo
        
        # Prétraiter l'image pour le modèle
        img_processed = img.resize((30, 30))
        img_array = np.array(img_processed)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Faire la prédiction
        predictions = model.predict(img_array)
        class_id = np.argmax(predictions)
        confidence = np.max(predictions) * 100
        
        # Afficher le résultat
        sign_name = signs.get(class_id, "Inconnu")
        result_text = f"🛑 {sign_name}\nConfiance: {confidence:.1f}%"
        label_result.config(text=result_text, fg='green' if confidence > 70 else 'orange')
        
    except Exception as e:
        label_result.config(text=f"❌ Erreur: {str(e)}", fg='red')

# Boutons
btn = tk.Button(window, text="📁 Choisir une image", 
                command=classify_image,
                font=('Arial', 12), bg='#4CAF50', fg='white',
                padx=20, pady=10)
btn.pack(pady=20)

tk.Label(window, text="Appuyez sur le bouton pour sélectionner une image", 
         font=('Arial', 10), bg='#f0f0f0').pack()

window.mainloop()