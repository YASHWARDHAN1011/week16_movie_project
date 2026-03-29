# Sentiment Analysis App (DistilBERT)

## Overview
This project is an end-to-end NLP application that predicts sentiment from text using a fine-tuned DistilBERT model.

## Features
- Predicts sentiment: Positive, Negative, Uncertain
- Confidence score for predictions
- Rule-based explanation system
- Interactive web UI using Gradio
- CSV export of predictions

## Model Details
- Model: DistilBERT (fine-tuned)
- Dataset: IMDB movie reviews
- Accuracy: ~87%
- F1 Score: ~0.87

## Project Structure
- app/ → UI + inference logic
- model/ → trained model
- results/ → predictions + analysis
- data/ → sample inputs

## How to Run

1. Install dependencies:
pip install -r requirements.txt

2. Run the app:
cd app
python app.py

3. Generate results:
python -m results.save_results

## Example Inputs
- This movie was amazing
- Worst movie ever
- Good but not great

## Limitations
- Cannot detect sarcasm well
- Works best on movie reviews
- Struggles with neutral sentences

## Future Improvements
- Add multilingual support
- Improve explainability
- Deploy online