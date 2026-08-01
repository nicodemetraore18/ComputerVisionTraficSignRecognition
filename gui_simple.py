# gui_simple.py - Version compatible avec Python 3.11
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("📌 Chargement du modèle...")

# Essayer de charger avec différentes méthodes
model = None
try:
    # Méthode 1: Chargement normal
    from keras.models import load_model
    model = load_model('traffic_classifier.h5', compile=False)
    print("✅ Modèle chargé avec succès !")
except Exception as e1:
    try:
        # Méthode 2: Avec TensorFlow 2.x
        import tensorflow as tf
        model = tf.keras.models.load_model('traffic_classifier.h5', compile=False)
        print("✅ Modèle chargé avec TensorFlow !")
    except Exception as e2:
        print(f"❌ Erreur: {e2}")
        print("\n💡 Solutions possibles:")
        print("1. Installez TensorFlow 2.15.0: pip install tensorflow==2.15.0")
        print("2. Ou utilisez le modèle enregistré avec pickle")
        exit()

# Si le modèle est chargé, afficher les infos
if model:
    print(f"📊 Shape d'entrée: {model.input_shape}")
    print(f"📊 Shape de sortie: {model.output_shape}")

# Dictionnaire des 43 panneaux (version française)
signs = {
    0: 'Limite 20 km/h', 1: 'Limite 30 km/h', 2: 'Limite 50 km/h',
    3: 'Limite 60 km/h', 4: 'Limite 70 km/h', 5: 'Limite 80 km/h',
    6: 'Fin limite 80', 7: 'Limite 100 km/h', 8: 'Limite 120 km/h',
    9: 'Interdiction dépasser', 10: 'Interdiction camions (>3.5t)',
    11: 'Priorité intersection', 12: 'Route prioritaire',
    13: 'Cédez le passage', 14: 'Stop', 15: 'Interdiction véhicules',
    16: 'Interdiction camions', 17: 'Interdiction entrer',
    18: 'Attention générale', 19: 'Virage dangereux gauche',
    20: 'Virage dangereux droite', 21: 'Virage double',
    22: 'Route bosselée', 23: 'Route glissante',
    24: 'Route rétrécit droite', 25: 'Travaux',
    26: 'Feux de signalisation', 27: 'Piétons',
    28: 'Enfants qui traversent', 29: 'Vélos',
    30: 'Attention glace/neige', 31: 'Animaux sauvages',
    32: 'Fin limites vitesse/dépassement', 33: 'Tourner à droite',
    34: 'Tourner à gauche', 35: 'Tout droit',
    36: 'Tout droit ou droite', 37: 'Tout droit ou gauche',
    38: 'Tenir droite', 39: 'Tenir gauche',
    40: 'Rond-point obligatoire', 41: 'Fin interdiction dépasser',
    42: 'Fin interdiction camions'
}

# Interface graphique
window = tk.Tk()
window.title("🚦 Reconnaissance des panneaux de signalisation")
window.geometry("600x650")
window.configure(bg='#2c3e50')

# Style
title = tk.Label(window, text="🚦 Reconnaissance des panneaux", 
                 font=('Arial', 20, 'bold'), bg='#2c3e50', fg='white')
title.pack(pady=20)

# Cadre pour l'image
frame_image = tk.Frame(window, bg='#34495e', padx=10, pady=10)
frame_image.pack(pady=10)

image_label = tk.Label(frame_image, bg='#34495e')
image_label.pack()

# Cadre pour le résultat
frame_result = tk.Frame(window, bg='#2c3e50')
frame_result.pack(pady=20)

label_result = tk.Label(frame_result, text="📸 Choisissez une image de panneau", 
                        font=('Arial', 14), bg='#2c3e50', fg='white')
label_result.pack()

label_confidence = tk.Label(frame_result, text="", 
                            font=('Arial', 12), bg='#2c3e50', fg='#ecf0f1')
label_confidence.pack()

def process_image():
    """Fonction principale de classification"""
    try:
        # Ouvrir la boîte de dialogue
        file_path = filedialog.askopenfilename(
            title="Choisir une image",
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.bmp *.gif"),
                ("Tous les fichiers", "*.*")
            ]
        )
        
        if not file_path:
            return
        
        # Afficher l'image
        img = Image.open(file_path)
        
        # Redimensionner pour l'affichage
        display_size = (250, 250)
        img_display = img.copy()
        img_display.thumbnail(display_size)
        photo = ImageTk.PhotoImage(img_display)
        image_label.config(image=photo)
        image_label.image = photo
        
        # Prétraiter pour le modèle
        img_processed = img.resize((30, 30))
        
        # Convertir en RGB si nécessaire
        if img_processed.mode != 'RGB':
            img_processed = img_processed.convert('RGB')
        
        # Convertir en array numpy
        img_array = np.array(img_processed)
        
        # Normaliser (essayer les deux méthodes)
        # Méthode 1: Normalisation [0,1]
        img_array = img_array / 255.0
        
        # Ajouter la dimension batch
        img_array = np.expand_dims(img_array, axis=0)
        
        print(f"📊 Shape image: {img_array.shape}")
        
        # Faire la prédiction
        predictions = model.predict(img_array, verbose=0)
        class_id = np.argmax(predictions[0])
        confidence = np.max(predictions[0]) * 100
        
        # Récupérer le nom du panneau
        sign_name = signs.get(class_id, f"Panneau #{class_id} (inconnu)")
        
        # Afficher le résultat
        result_text = f"✅ {sign_name}"
        confidence_text = f"🎯 Confiance: {confidence:.1f}%"
        
        label_result.config(text=result_text, fg='#2ecc71' if confidence > 70 else '#f1c40f')
        label_confidence.config(text=confidence_text)
        
        # Couleur selon la confiance
        if confidence > 90:
            label_result.config(fg='#2ecc71')  # Vert
        elif confidence > 70:
            label_result.config(fg='#f1c40f')  # Jaune
        else:
            label_result.config(fg='#e74c3c')  # Rouge
            
        print(f"📌 Résultat: {sign_name} (confiance: {confidence:.1f}%)")
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        label_result.config(text=f"❌ Erreur: {str(e)}", fg='#e74c3c')
        label_confidence.config(text="")

# Bouton pour choisir l'image
btn_style = {'font': ('Arial', 12), 'padx': 30, 'pady': 15}

btn_upload = tk.Button(window, text="📁 Choisir une image", 
                       command=process_image,
                       bg='#3498db', fg='white',
                       **btn_style)
btn_upload.pack(pady=20)

# Bouton pour quitter
btn_quit = tk.Button(window, text="❌ Quitter", 
                     command=window.quit,
                     bg='#e74c3c', fg='white',
                     **btn_style)
btn_quit.pack(pady=10)

# Pied de page
footer = tk.Label(window, text="Projet de reconnaissance de panneaux - IA", 
                  font=('Arial', 9), bg='#2c3e50', fg='#7f8c8d')
footer.pack(side='bottom', pady=10)

print("\n🚀 Application prête !")
print("📸 Cliquez sur 'Choisir une image' pour tester")

window.mainloop()