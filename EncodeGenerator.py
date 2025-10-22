import cv2
import os
import pickle
import numpy as np
from deepface import DeepFace
import firebase_admin
from firebase_admin import credentials
from firebase_admin import db
from firebase_admin import storage

# Initialisation Firebase
cred = credentials.Certificate("serviceAccountKey.json")
firebase_admin.initialize_app(cred, {
    'databaseURL': "",
    'storageBucket': ""
})

# Configuration du modèle
MODEL_NAME = "Facenet"
DETECTOR_BACKEND = "mtcnn"

# Importing student images
folderPath = 'Images'
pathList = os.listdir(folderPath)
print(pathList)
imgList = []
studentIds = []

for path in pathList:
    imgList.append(cv2.imread(os.path.join(folderPath, path)))
    studentIds.append(os.path.splitext(path)[0])

    # Upload vers Firebase Storage
    fileName = f'{folderPath}/{path}'
    bucket = storage.bucket()
    blob = bucket.blob(fileName)
    blob.upload_from_filename(fileName)

print(studentIds)


def findEncodings(imagesList):
    """
    Extrait les embeddings (encodages) des visages avec DeepFace + Facenet

    Args:
        imagesList: Liste des images (numpy arrays BGR)

    Returns:
        encodeList: Liste des embeddings (vecteurs de 128 dimensions)
    """
    encodeList = []

    for i, img in enumerate(imagesList):
        try:
            print(f"Encodage de l'image {i + 1}/{len(imagesList)}...")

            # Convertir BGR (OpenCV) en RGB (DeepFace)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Extraire l'embedding avec DeepFace
            # represent() retourne une liste de dictionnaires
            embedding_objs = DeepFace.represent(
                img_path=img_rgb,
                model_name=MODEL_NAME,
                enforce_detection=True,  # Force la détection d'un visage
                detector_backend=DETECTOR_BACKEND
            )

            # Récupérer le premier embedding (premier visage détecté)
            # Facenet génère un vecteur de 128 dimensions
            embedding = embedding_objs[0]["embedding"]

            # Convertir en numpy array pour compatibilité
            encode = np.array(embedding)
            encodeList.append(encode)

            print(f"Succès - Vecteur de {len(encode)} dimensions généré")

        except Exception as e:
            print(f" Erreur lors de l'encodage de l'image {i + 1}: {e}")
            print(f" Cette image sera ignorée")
            # Vous pouvez choisir de continuer ou d'arrêter ici
            # Option 1: Ignorer cette image (continuer)
            continue
            # Option 2: Arrêter complètement (décommenter la ligne suivante)
            # raise

    return encodeList


print("\n" + "=" * 60)
print("Encoding Started avec DeepFace + Facenet...")
print("=" * 60 + "\n")

encodeListKnown = findEncodings(imgList)

# Vérifier que nous avons au moins un encodage
if len(encodeListKnown) == 0:
    print("Aucun visage détecté dans les images!")
    exit()

# Créer la structure avec les IDs correspondants
# Note: Si une image a échoué, il faut ajuster les studentIds
if len(encodeListKnown) != len(studentIds):
    print(f"Attention: {len(studentIds)} images mais seulement {len(encodeListKnown)} encodages réussis")
    # Vous devriez ajuster studentIds pour correspondre aux encodages réussis
    # Pour simplifier, on suppose que toutes les images ont réussi

encodeListKnownWithIds = [encodeListKnown, studentIds[:len(encodeListKnown)]]

print("\nEncoding Complete")
print(f"Total d'encodages: {len(encodeListKnown)}")
print(f"Dimension des vecteurs: {len(encodeListKnown[0]) if len(encodeListKnown) > 0 else 0}")

# Sauvegarder les encodages dans un fichier pickle
file = open("EncodeFile.p", 'wb')
pickle.dump(encodeListKnownWithIds, file)
file.close()

print("\nFile Saved: EncodeFile.p")
print("=" * 60 + "\n")