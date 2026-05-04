import os
from PIL import Image
import torch
from transformers import DetrImageProcessor, DetrForObjectDetection


class TableDetector:
    def __init__(self, model_name="TahaDouaji/detr-doc-table-detection", threshold=0.8):
        self.threshold = threshold

        try:
            self.processor = DetrImageProcessor.from_pretrained(model_name)
            self.model = DetrForObjectDetection.from_pretrained(model_name)
        except Exception as e:
            raise RuntimeError(f"Erreur lors du chargement du modèle: {e}")

    def predict(self, image_path: str):
        # 1. Vérifier que le fichier existe
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image introuvable: {image_path}")

        # 2. Charger l’image
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            raise ValueError(f"Impossible de lire l'image: {e}")

        try:
            # 3. Préparation
            inputs = self.processor(images=image, return_tensors="pt")

            # 4. Prédiction
            with torch.no_grad():
                outputs = self.model(**inputs)

            # 5. Post-process
            target_sizes = torch.tensor([image.size[::-1]])
            results = self.processor.post_process_object_detection(
                outputs,
                target_sizes=target_sizes,
                threshold=self.threshold
            )[0]

            # 6. Formatage des résultats
            detections = []
            for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
                detections.append({
                    "label": self.model.config.id2label[label.item()],
                    "score": round(score.item(), 3),
                    "box": [round(i, 2) for i in box.tolist()]
                })

            return detections

        except Exception as e:
            raise RuntimeError(f"Erreur lors de la prédiction: {e}")
        
    def crop_table(self, image, box, output_path="cropped_table.jpg"):
            cropped = image.crop(box)
            cropped.save(output_path)
            return output_path