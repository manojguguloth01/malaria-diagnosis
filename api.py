from fastapi import FastAPI, File, UploadFile, Header, HTTPException
from dotenv import load_dotenv
import os
import tensorflow as tf
import numpy as np
from PIL import Image
import io

# Load environment variables
load_dotenv()

API_KEY = os.getenv("API_KEY")

app = FastAPI(title="Malaria Diagnosis API")

# Load trained model
model = tf.keras.models.load_model("malaria_model.h5")

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    x_api_key: str = Header(...)
):
    # 🔐 API Key validation
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

    try:
        # Read image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # ✅ Resize for MobileNetV2
        image = image.resize((224, 224))

        # Normalize
        image = np.array(image) / 255.0
        image = np.expand_dims(image, axis=0)

        # 🔮 Prediction
        pred = model.predict(image)

        # ✅ SAFE prediction logic (sigmoid or softmax)
        if pred.shape[-1] == 1:
            score = float(pred[0][0])
        else:
            score = float(pred[0][1])

        if score < 0.5:
            result = "Malaria Infected"
            confidence = (1 - score) * 100
        else:
            result = "Healthy"
            confidence = score * 100

        return {
            "prediction": result,
            "confidence": round(confidence, 2)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
