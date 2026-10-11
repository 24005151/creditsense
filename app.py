"""Gradio web app for CreditSense (also run by Hugging Face).

Placeholder for now: takes income and echoes it back. The model gets
connected in Week 6.
"""
import gradio as gr


def check(annual_income):
    """Return a status message for the given income."""
    return f"App is running. Income received: £{annual_income or 0:,.0f}. Model not connected yet."


demo = gr.Interface(
    fn=check,
    inputs=gr.Number(label="Annual income (£)", value=30000),
    outputs=gr.Textbox(label="Result"),
    title="CreditSense prototype",
)

if __name__ == "__main__":
    demo.launch()
