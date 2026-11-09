"""Local Gradio smoke test for CreditSense.

This interface echoes income. The saved baseline model, explanations and
applicant notices still need connecting.
"""
import gradio as gr


def check(annual_income):
    """Return a status message for the given income."""
    # Show zero if the income box is left blank.
    return f"App is running. Income received: £{annual_income or 0:,.0f}. Model not connected yet."


# Start with an example income so the interface can be checked straight away.
demo = gr.Interface(
    fn=check,
    inputs=gr.Number(label="Annual income (£)", value=30000),
    outputs=gr.Textbox(label="Result"),
    title="CreditSense prototype",
)

# Launch the local server when this file is run directly.
if __name__ == "__main__":
    demo.launch()
