import pickle
import cv2
import numpy as np
import joblib
import time

from pathlib import Path
from scipy.spatial.distance import cdist

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException
)

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from descriptor import (
    fct_Bitdesc,
    fct_glcm,
    fct_haralick
)



BASE_DIR = Path(__file__).resolve().parent

DOSSIER_SIGNATURES = BASE_DIR / "signatures"



BASES = {
    "glcm": "signature_glcm.npy",
    "haralick": "signature_haralick.npy",
    "bitdesc": "signature_bitdesc.npy",
    "bitdesc_haralick": "signature_bitdesc_haralick.npy",
    "bitdesc_glcm": "signature_bitdesc_glcm.npy"
}


DESCRIPTIONS = {
    "glcm": "Matrice de cooccurrence des niveaux de gris",
    "haralick": "Descripteur Haralick",
    "bitdesc": "Descripteur Bitdesc",
    "bitdesc_haralick": "Combinaison Bitdesc et Haralick",
    "bitdesc_glcm": "Combinaison Bitdesc et GLCM"
}


DIMENSIONS = {
    "glcm": 6,
    "haralick": 13,
    "bitdesc": 14,
    "bitdesc_haralick": 27,
    "bitdesc_glcm": 20
}



DISTANCES = {
    "euclidean": "Distance euclidienne",
    "cityblock": "Distance Manhattan",
    "chebyshev": "Distance Chebyshev",
    "canberra": "Distance Canberra"
}



app = FastAPI(
    title="CBIR - Recherche d'images",
    description="API de recherche d'images similaires par descripteurs visuels",
    version="1.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)



def charger_donnees():

    bases = {}

    for nom, fichier in BASES.items():

        chemin = DOSSIER_SIGNATURES / fichier

        if not chemin.exists():

            raise FileNotFoundError(
                f"Base introuvable : {chemin}"
            )

        bases[nom] = np.load(chemin)

    

    chemin_metadata = (
        DOSSIER_SIGNATURES / "metadata_images.pickle"
    )

    if not chemin_metadata.exists():

        raise FileNotFoundError(
            "Fichier metadata_images.pickle introuvable."
        )

    with open(chemin_metadata, "rb") as fichier:

        metadata = pickle.load(fichier)


    scalers = {}

    for nom in ["bitdesc_haralick", "bitdesc_glcm"]:

        chemin_scaler = (
            DOSSIER_SIGNATURES / f"scaler_{nom}.joblib"
        )

        if not chemin_scaler.exists():

            raise FileNotFoundError(
                f"Scaler introuvable : {chemin_scaler}"
            )

        scalers[nom] = joblib.load(chemin_scaler)

    for nom, base in bases.items():

        if len(base) != len(metadata):

            raise ValueError(
                f"Nombre de lignes incorrect pour {nom}."
            )

        if base.shape[1] != DIMENSIONS[nom]:

            raise ValueError(
                f"Dimension incorrecte pour {nom}."
            )

    return bases, metadata, scalers


BASES_CHARGEES, METADATA, SCALERS = charger_donnees()



def extraire_signature(image, descripteur):

    if descripteur == "glcm":

        signature = fct_glcm(image)

    elif descripteur == "haralick":

        signature = fct_haralick(image)

    elif descripteur == "bitdesc":

        signature = fct_Bitdesc(image)

    elif descripteur == "bitdesc_haralick":

        signature = (
            fct_Bitdesc(image)
            + fct_haralick(image)
        )

    elif descripteur == "bitdesc_glcm":

        signature = (
            fct_Bitdesc(image)
            + fct_glcm(image)
        )

    else:

        raise ValueError("Descripteur inconnu.")

    return np.asarray(
        signature,
        dtype=np.float64
    )



@app.get("/health")
def health():

    return {
        "status": "ok",
        "message": "API CBIR opérationnelle",
        "nombre_images": len(METADATA),
        "bases_disponibles": list(BASES.keys())
    }



@app.get("/options")
def options():

    descripteurs = []

    for nom in BASES:

        descripteurs.append({
            "nom": nom,
            "description": DESCRIPTIONS[nom],
            "dimension": DIMENSIONS[nom]
        })

    distances = []

    for nom, description in DISTANCES.items():

        distances.append({
            "nom": nom,
            "description": description
        })

    return {
        "descripteurs": descripteurs,
        "distances": distances
    }



@app.post("/recherche")
async def recherche(

    fichier: UploadFile = File(...),

    descripteur: str = Form(...),

    distance: str = Form(...),

    k: int = Form(10)

):

    temps_debut = time.perf_counter()

  
    if descripteur not in BASES_CHARGEES:

        raise HTTPException(
            status_code=422,
            detail="Descripteur invalide. Choisissez un descripteur disponible."
        )

   
    if distance not in DISTANCES:

        raise HTTPException(
            status_code=422,
            detail="Distance invalide. Choisissez une distance disponible."
        )

   
    if k < 1 or k > 50:

        raise HTTPException(
            status_code=422,
            detail="La valeur de k doit être comprise entre 1 et 50."
        )


    if not fichier.filename:

        raise HTTPException(
            status_code=400,
            detail="Aucun fichier fourni."
        )

    contenu = await fichier.read()

    if not contenu:

        raise HTTPException(
            status_code=400,
            detail="Le fichier envoyé est vide."
        )

   

    image = cv2.imdecode(
        np.frombuffer(
            contenu,
            dtype=np.uint8
        ),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:

        raise HTTPException(
            status_code=400,
            detail="Le fichier envoyé n'est pas une image valide."
        )

    
    try:

        signature = extraire_signature(
            image,
            descripteur
        )

        if not np.all(np.isfinite(signature)):

            raise ValueError(
                "La signature contient des valeurs invalides."
            )

        

        if descripteur in SCALERS:

            signature = SCALERS[descripteur].transform(
                signature.reshape(1, -1)
            )[0]

       
       

        database = BASES_CHARGEES[descripteur]

        if signature.shape[0] != database.shape[1]:

            raise ValueError(
                "Dimension de signature incorrecte."
            )

        distances_calculees = cdist(
            signature.reshape(1, -1),
            database,
            metric=distance
        )[0]

        # Vérification des distances

        if not np.all(np.isfinite(distances_calculees)):

            raise ValueError(
                "Le calcul des distances a produit des valeurs invalides."
            )

        
        meilleurs_indices = np.argsort(
            distances_calculees
        )[:k]

        resultats = []

        for rang, index in enumerate(
            meilleurs_indices,
            start=1
        ):

            image_info = METADATA[int(index)]

            resultats.append({

                "rang": rang,

                "index": int(index),

                "nom": image_info["nom"],

                "classe": image_info["desc"],

                "distance": float(
                    distances_calculees[index]
                ),

                "image": f"/images/{int(index)}"

            })

        temps_ms = (
            time.perf_counter() - temps_debut
        ) * 1000

        return {

            "descripteur": descripteur,

            "distance": distance,

            "k": k,

            "nombre_resultats": len(resultats),

            "temps_ms": round(temps_ms, 2),

            "resultats": resultats

        }

    except HTTPException:

        raise

    except Exception as erreur:

        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant la recherche : {str(erreur)}"
        )



@app.get("/images/{index}")
def afficher_image(index: int):

    if index < 0 or index >= len(METADATA):

        raise HTTPException(
            status_code=404,
            detail="Index d'image invalide."
        )

    chemin = Path(
        METADATA[index]["chemin"]
    )

    if not chemin.is_file():

        raise HTTPException(
            status_code=404,
            detail="Fichier image introuvable sur le disque."
        )

    return FileResponse(chemin)