from app.detector import TableDetector
from PIL import Image

detector = TableDetector()

image_path = "tests/data/image_vide.jpg"

results = detector.predict(image_path)

print(results)

if not results:
    print("Aucune table détectée")
else:
    box = results[0]["box"]
    print(box)

    # charger l'image
    image = Image.open(image_path)

    # crop avec les coordonnées détectées
    cropped = image.crop(box)

    # sauvegarder
    cropped.save("tests/data/cropped_table.jpg")