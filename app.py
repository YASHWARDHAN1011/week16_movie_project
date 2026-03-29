import gradio as gr
from inference import predict, explain

# Main prediction function
def app_predict(text):
    label, confidence, _ = predict(text)  # unpack 3 values
    explanation = explain(text)

    # Add emoji for better UX
    if label == "POSITIVE":
        emoji = "😊"
    elif label == "NEGATIVE":
        emoji = "😡"
    else:
        emoji = "😐"

    # Return formatted output
    return f"""
### {emoji} Prediction: **{label}**

**Confidence:** {round(confidence, 4)}

---

**Explanation:**
{explanation}
"""

# Build UI
with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown("# 🎬 Sentiment Analysis App")
    gr.Markdown("Analyze text sentiment using a fine-tuned DistilBERT model")

    with gr.Row():
        input_text = gr.Textbox(
            lines=4,
            placeholder="Type your review here...",
            label="Enter Text"
        )

    # Example inputs (clickable)
    gr.Examples(
        examples=[
            "This movie was amazing",
            "Worst movie ever",
            "Good but not great",
            "I absolutely loved it",
            "Terrible waste of time"
        ],
        inputs=input_text
    )

    predict_btn = gr.Button("Analyze Sentiment 🚀")

    output = gr.Markdown()

    predict_btn.click(
        fn=app_predict,
        inputs=input_text,
        outputs=output
    )

# Launch app
demo.launch()