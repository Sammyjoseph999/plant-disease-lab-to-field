"""Classes shared by PlantVillage (lab photos, 38 classes) and PlantDoc (field photos, 28 classes).

Every PlantDoc class has a PlantVillage counterpart. Ten PlantVillage classes have none
(for example orange citrus greening and grape esca); they are left out of all comparisons.
"""

SHARED = {
    "Apple___Apple_scab": "Apple Scab Leaf",
    "Apple___Cedar_apple_rust": "Apple rust leaf",
    "Apple___healthy": "Apple leaf",
    "Blueberry___healthy": "Blueberry leaf",
    "Cherry_(including_sour)___healthy": "Cherry leaf",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Corn Gray leaf spot",
    "Corn_(maize)___Common_rust_": "Corn rust leaf",
    "Corn_(maize)___Northern_Leaf_Blight": "Corn leaf blight",
    "Grape___Black_rot": "grape leaf black rot",
    "Grape___healthy": "grape leaf",
    "Peach___healthy": "Peach leaf",
    "Pepper,_bell___Bacterial_spot": "Bell_pepper leaf spot",
    "Pepper,_bell___healthy": "Bell_pepper leaf",
    "Potato___Early_blight": "Potato leaf early blight",
    "Potato___Late_blight": "Potato leaf late blight",
    "Raspberry___healthy": "Raspberry leaf",
    "Soybean___healthy": "Soyabean leaf",
    "Squash___Powdery_mildew": "Squash Powdery mildew leaf",
    "Strawberry___healthy": "Strawberry leaf",
    "Tomato___Bacterial_spot": "Tomato leaf bacterial spot",
    "Tomato___Early_blight": "Tomato Early blight leaf",
    "Tomato___Late_blight": "Tomato leaf late blight",
    "Tomato___Leaf_Mold": "Tomato mold leaf",
    "Tomato___Septoria_leaf_spot": "Tomato Septoria leaf spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Tomato two spotted spider mites leaf",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato leaf yellow virus",
    "Tomato___Tomato_mosaic_virus": "Tomato leaf mosaic virus",
    "Tomato___healthy": "Tomato leaf",
}

CLASSES = sorted(SHARED)                      # model output order
PLANTDOC_TO_PLANTVILLAGE = {v: k for k, v in SHARED.items()}


def crop(plantvillage_class: str) -> str:
    return plantvillage_class.split("___")[0]
