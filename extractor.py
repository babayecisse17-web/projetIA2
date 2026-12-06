import os
import pickle
import cv2
import joblib
import numpy as np

from pathlib import Path
from sklearn.preprocessing import StandardScaler

from descriptor import fct_Bitdesc, fct_glcm, fct_haralick


BASE_DIR = Path(__file__).resolve().parent
DOSSIER_DATASET = BASE_DIR / "dataset" / "dataset"
DOSSIER_SIGNATURES = BASE_DIR / "signatures"

EXTENSIONS_VALIDES = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif")

DESCRIPTEURS = {
    "glcm": fct_glcm,
    "haralick": fct_haralick,
    "bitdesc": fct_Bitdesc
}

DIMENSIONS_ATTENDUES = {
    "glcm": 6,
    "haralick": 13,
    "bitdesc": 14
}


def indexer_dataset(dossier_racine):

    signatures = {
        "glcm": [],
        "haralick": [],
        "bitdesc": []
    }

    metadata_images = {}

    nombre_images = 0
    nombre_images_invalides = 0

    for racine, sous_dossiers, fichiers in os.walk(dossier_racine):

        sous_dossiers.sort()

        for fichier in sorted(fichiers):

            if not fichier.lower().endswith(EXTENSIONS_VALIDES):
                continue

            chemin_complet = os.path.join(racine, fichier)

            nom_dossier_parent = os.path.basename(racine)

            image = cv2.imread(chemin_complet, 0)

            if image is None:
                print(f"Image illisible : {chemin_complet}")
                nombre_images_invalides += 1
                continue

            nombre_images += 1

            try:

                vecteurs = {}

                for nom_desc, fonction in DESCRIPTEURS.items():

                    vecteur = fonction(image)

                    if vecteur is None:
                        raise ValueError(
                            f"Signature vide : {nom_desc}"
                        )

                    vecteur = np.asarray(
                        vecteur,
                        dtype=np.float64
                    )

                    dimension = DIMENSIONS_ATTENDUES[nom_desc]

                    if vecteur.size != dimension:
                        raise ValueError(
                            f"Dimension incorrecte : {nom_desc}"
                        )

                    if not np.all(np.isfinite(vecteur)):
                        raise ValueError(
                            f"Valeur invalide : {nom_desc}"
                        )

                    vecteurs[nom_desc] = vecteur

                index_courant = len(metadata_images)

                for nom_desc in DESCRIPTEURS:

                    signatures[nom_desc].append(
                        vecteurs[nom_desc]
                    )

                metadata_images[index_courant] = {
                    "nom": fichier,
                    "desc": nom_dossier_parent,
                    "chemin": chemin_complet
                }

            except Exception as erreur:

                nombre_images_invalides += 1

                print(
                    f"Image ignorée : {chemin_complet}"
                )

                print(f"Raison : {erreur}")

                continue

    if not metadata_images:
        raise ValueError(
            "Aucune image valide trouvée."
        )

    bases_signatures = {}

    for nom_desc in DESCRIPTEURS:

        bases_signatures[nom_desc] = np.array(
            signatures[nom_desc],
            dtype=np.float64
        )

    print("\nBilan de l'indexation")
    print("---------------------")
    print(f"Images analysées : {nombre_images}")
    print(f"Images ignorées : {nombre_images_invalides}")
    print(f"Images conservées : {len(metadata_images)}")

    return bases_signatures, metadata_images


def construire_combinaison(nom_a, nom_b, dossier_signatures):

    base_a = np.load(
        dossier_signatures / f"signature_{nom_a}.npy"
    )

    base_b = np.load(
        dossier_signatures / f"signature_{nom_b}.npy"
    )

    if base_a.shape[0] != base_b.shape[0]:
        raise ValueError(
            "Les bases ne contiennent pas le même nombre d'images."
        )

    X = np.hstack([base_a, base_b])

    scaler = StandardScaler()

    X_normalise = scaler.fit_transform(X)

    if not np.all(np.isfinite(X_normalise)):
        raise ValueError(
            f"La normalisation de {nom_a}_{nom_b} contient des valeurs invalides."
        )

    nom_combine = f"{nom_a}_{nom_b}"

    np.save(
        dossier_signatures / f"signature_{nom_combine}.npy",
        X_normalise
    )

    joblib.dump(
        scaler,
        dossier_signatures / f"scaler_{nom_combine}.joblib"
    )

    print(f"\nBase combinée créée : {nom_combine}")
    print(f"Dimension : {X_normalise.shape}")


def charger_base(signatures, metadata):

    database = np.load(signatures)

    with open(metadata, "rb") as f:
        metadata_images = pickle.load(f)

    return database, metadata_images


def verifier_bases(dossier_signatures, metadata_images):

    nombre_images = len(metadata_images)

    fichiers_bases = [
        "signature_glcm.npy",
        "signature_haralick.npy",
        "signature_bitdesc.npy",
        "signature_bitdesc_haralick.npy",
        "signature_bitdesc_glcm.npy"
    ]

    for nom_fichier in fichiers_bases:

        chemin = dossier_signatures / nom_fichier

        database = np.load(chemin)

        if database.shape[0] != nombre_images:
            raise ValueError(
                f"Erreur dans {nom_fichier} : "
                f"{database.shape[0]} images au lieu de {nombre_images}."
            )

        print(f"{nom_fichier} : {database.shape}")


if __name__ == "__main__":

    if not DOSSIER_DATASET.is_dir():

        raise FileNotFoundError(
            f"Dossier dataset introuvable : {DOSSIER_DATASET}"
        )

    DOSSIER_SIGNATURES.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Début de l'indexation du dataset...")

    bases_signatures, metadata_reference = indexer_dataset(
        DOSSIER_DATASET
    )

    for desc, database in bases_signatures.items():

        np.save(
            DOSSIER_SIGNATURES / f"signature_{desc}.npy",
            database
        )

        print(f"\nBase créée : signature_{desc}.npy")
        print(f"Nombre d'images : {database.shape[0]}")
        print(f"Dimension : {database.shape}")

    with open(
        DOSSIER_SIGNATURES / "metadata_images.pickle",
        "wb"
    ) as f:

        pickle.dump(metadata_reference, f)

    construire_combinaison(
        "bitdesc",
        "haralick",
        DOSSIER_SIGNATURES
    )

    construire_combinaison(
        "bitdesc",
        "glcm",
        DOSSIER_SIGNATURES
    )

    verifier_bases(
        DOSSIER_SIGNATURES,
        metadata_reference
    )

    print("\nIndexation terminée avec succès.")