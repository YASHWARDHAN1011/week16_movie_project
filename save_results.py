import pandas as pd
from app.inference import predict

# Sample test inputs
texts = [
    "This movie was amazing",
    "Worst movie ever",
    "Good but not great",
    "I absolutely loved it",
    "Terrible waste of time"
]

results = []

for text in texts:
    label, confidence, _ = predict(text)
    results.append({
        "text": text,
        "label": label,
        "confidence": round(confidence, 4)
    })

# Save to CSV
df = pd.DataFrame(results)
df.to_csv("predictions.csv", index=False)

print("Results saved to predictions.csv")