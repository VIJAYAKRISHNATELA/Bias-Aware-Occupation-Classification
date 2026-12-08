
from pathlib import Path
import json

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification




BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_ID = "vijayakrishnatela/bias-aware-occupation-classification"

PROFESSION_FILE = BASE_DIR / "models" / "profession_names.json"


device = torch.device("cpu")



tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)

model.to(device)
model.eval()



with open(PROFESSION_FILE, "r", encoding="utf-8") as file:
    profession_names = json.load(file)


app = FastAPI(
    title="Bias-Aware Occupation Classification API",
    description="Predicts occupations from biography text using fine-tuned BERT.",
    version="1.0.0"
)


class BiographyRequest(BaseModel):
    biography: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Biography text used for occupation prediction."
    )


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": True,
        "model": "BERT",
        "number_of_classes": len(profession_names),
        "device": str(device)
    }


@app.post(
    "/predict",
    responses={
        400: {
            "description": "Biography cannot contain only whitespace."
        }
    }
)
def predict_occupation(request: BiographyRequest):

    biography = request.biography.strip()

    if not biography:
        raise HTTPException(
            status_code=400,
            detail="Biography cannot contain only whitespace."
        )


    inputs = tokenizer(
        biography,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=192
    )

  
    with torch.inference_mode():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)

    # Get top 3 predictions
    top_probabilities, top_indices = torch.topk(
        probabilities,
        k=3,
        dim=1
    )

    predictions = []

    for probability, class_index in zip(
        top_probabilities[0],
        top_indices[0]
    ):
        occupation_id = str(class_index.item())

        predictions.append({
            "occupation": profession_names[occupation_id],
            "probability": round(probability.item(), 4)
        })

    return {
        "predicted_occupation": predictions[0]["occupation"],
        "score": predictions[0]["probability"],
        "top_3_predictions": predictions
    }
