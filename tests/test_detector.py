from app.detector import TableDetector
from PIL import Image
import os
import pytest


@pytest.fixture
def detecteur():
    return TableDetector()


# CAS DE SUCCÈS - FACTURE
def test_detection_facture_valide(detecteur):
    image = "tests/data/invoice_sample.jpg"
    resultats = detecteur.predict(image)

    assert isinstance(resultats, list)
    assert len(resultats) > 0

    for detection in resultats:
        assert "label" in detection
        assert "score" in detection
        assert "box" in detection


# CAS DE SUCCÈS - BANQUE
def test_detection_document_bancaire(detecteur):
    image = "tests/data/releve_bancaire.jpg"
    resultats = detecteur.predict(image)

    assert isinstance(resultats, list)
    assert len(resultats) > 0

    for detection in resultats:
        assert "label" in detection
        assert "score" in detection
        assert "box" in detection


# CAS D'ERREUR - FICHIER INEXISTANT
def test_image_introuvable(detecteur):
    with pytest.raises(FileNotFoundError):
        detecteur.predict("tests/data/fichier_inexistant.jpg")


# CAS D'ERREUR - IMAGE SANS TABLE
def test_image_sans_table(detecteur):
    image = "tests/data/image_vide.jpg"
    resultats = detecteur.predict(image)

    assert isinstance(resultats, list)
    assert len(resultats) == 0


# TEST CROPPING TABLE
def test_decoupage_table(detecteur):
    image = "tests/data/invoice_sample.jpg"
    resultats = detecteur.predict(image)

    assert len(resultats) > 0

    box = resultats[0]["box"]

    image = Image.open(image)

    chemin_sortie = "tests/data/table_decoupee.jpg"
    resultat_chemin = detecteur.crop_table(image, box, chemin_sortie)

    assert os.path.exists(resultat_chemin)