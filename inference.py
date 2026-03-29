"""
inference.py — Core prediction logic
Uses a pre-trained HuggingFace model (no Week 15 needed)
"""

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ── MODEL ──────────────────────────────────────────────────────
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

print("Loading model... (first time downloads ~250MB, be patient)")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()
print("✅ Model loaded!")

id2label = model.config.id2label  # {0: 'NEGATIVE', 1: 'POSITIVE'}


# ── 1. BASE PREDICTION ─────────────────────────────────────────
def predict(text: str):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )
    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)[0]
    pred_id = torch.argmax(probs).item()
    return id2label[pred_id], probs[pred_id].item(), probs.tolist()


# ── 2. UNCERTAIN THRESHOLD ─────────────────────────────────────
def predict_with_threshold(text: str, threshold: float = 0.80):
    label, confidence, probs = predict(text)
    if confidence < threshold:
        return "UNCERTAIN", confidence, probs
    return label, confidence, probs


# ── 3. LONG TEXT CHUNKING ──────────────────────────────────────
def predict_long_text(text: str, threshold: float = 0.80):
    chunks = [text[i:i+300] for i in range(0, len(text), 300)]
    all_probs = []
    for chunk in chunks:
        if chunk.strip():
            _, _, probs = predict(chunk)
            all_probs.append(probs)
    avg = np.mean(all_probs, axis=0)
    pred_id = int(np.argmax(avg))
    confidence = float(avg[pred_id])
    label = id2label[pred_id]
    if confidence < threshold:
        return "UNCERTAIN", confidence, avg.tolist()
    return label, confidence, avg.tolist()


# ── 4. KEYWORD EXPLANATION ─────────────────────────────────────
POS_WORDS = ["love","loved","amazing","great","awesome","fantastic",
             "best","excellent","wonderful","brilliant","perfect",
             "beautiful","enjoyed","happy","outstanding","superb"]
NEG_WORDS = ["hate","hated","worst","boring","bad","terrible",
             "waste","awful","horrible","disgusting","poor",
             "disappointing","useless","pathetic","dreadful","failed"]

def simple_explanation(text: str) -> str:
    t = text.lower()
    pos = [w for w in POS_WORDS if w in t]
    neg = [w for w in NEG_WORDS if w in t]
    if pos and not neg:
        return f"✅ Positive words found: {pos}"
    if neg and not pos:
        return f"❌ Negative words found: {neg}"
    if pos and neg:
        return f"⚠️ Mixed — Positive: {pos}  |  Negative: {neg}"
    return "🔍 No strong keywords. Model used full context to decide."


# ── 5. MASTER FUNCTION (called by app.py) ──────────────────────
def analyze(text: str, threshold: float = 0.80) -> dict:
    if not text or not text.strip():
        return {
            "label": "ERROR",
            "confidence": 0.0,
            "probabilities": {},
            "explanation": "⚠️ Please enter some text."
        }

    if len(text) > 400:
        label, confidence, probs = predict_long_text(text, threshold)
    else:
        label, confidence, probs = predict_with_threshold(text, threshold)

    prob_dict = {id2label[i]: round(p, 4) for i, p in enumerate(probs)}

    return {
        "label": label,
        "confidence": round(confidence, 4),
        "probabilities": prob_dict,
        "explanation": simple_explanation(text)
    }

# -------------------------------
# Explanation (rule-based)
# -------------------------------

positive_words = ["love", "amazing", "great", "awesome", "fantastic", "best"]
negative_words = ["hate", "worst", "boring", "bad", "terrible", "waste"]

def explain(text):
    text = text.lower()

    pos = [w for w in positive_words if w in text]
    neg = [w for w in negative_words if w in text]

    if pos and not neg:
        return f"Positive words detected: {pos}"
    if neg and not pos:
        return f"Negative words detected: {neg}"
    if pos and neg:
        return f"Mixed sentiment → +{pos}, -{neg}"

    return "No strong keywords detected."