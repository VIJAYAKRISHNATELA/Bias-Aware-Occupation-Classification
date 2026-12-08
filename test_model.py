
import torch
import json
from transformers import AutoTokenizer, AutoModelForSequenceClassification


MODEL_DIR = "models/bert_best_model"


tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR,
    local_files_only=True
)


model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR,
    local_files_only=True
)


with open("models/profession_names.json", "r") as file:
    profession_names = json.load(file)


device = torch.device("cpu")
model.to(device)
model.eval()


biography = """
She is a software engineer with experience in Python,
machine learning, software development and data science.
She has worked on several technology projects.
"""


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


predicted_class = torch.argmax(probabilities, dim=1).item()
confidence = probabilities[0][predicted_class].item()

predicted_occupation = profession_names[str(predicted_class)]

print("\nOCCUPATION PREDICTION")
print("=" * 40)
print("Biography:", biography.strip())
print("Predicted occupation:", predicted_occupation)
print(f"Model score: {confidence:.4f}")
