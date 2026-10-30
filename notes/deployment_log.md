# Deployment log

Updated 30 October 2026. These are the three deployment attempts and the local route agreed with Dr Kovvuri. Some attempt dates weren't recorded here.

| Attempt | Recorded period | Outcome | Action taken |
| --- | --- | --- | --- |
| Standard Hugging Face Gradio SDK | 11 October setup | The SDK appeared to require payment on my account. I reported it to Dr Kovvuri. | Tried Gradio-Lite on his suggestion. |
| Static Space with Gradio-Lite | 11 to 20 October setup | The app didn't load successfully. I also recorded browser-package limitations in the decision log. | Tried ZeroGPU on his suggestion. |
| Gradio Space on ZeroGPU | Following the 20 October route change; exact attempt date not recorded | ZeroGPU also required PRO during setup. | Moved to the agreed local route. |

## Agreed route

Dr Kovvuri confirmed that I can run locally because of the Hugging Face issues and that this is marked the same as a hosted Space. I'm using local Gradio from here. I need to keep his original confirmation with the assessment evidence.

Use the project Python 3.12 `.venv`, install the requirements and launch `python app.py`. Open the local address printed by Gradio. The README gives the setup steps.

At the moment, `app.py` just echoes income. I still need to connect the risk model, technical explanation and applicant decline notice.

## Remaining demonstration checks

- Launch the completed app from the documented environment and load its saved pipeline.
- Exercise an accepted record, a declined record and a known failure case.
- Check missing and invalid inputs and confirm that the explanation matches the actual prediction.
- Keep a screen recording as a demonstration backup alongside a working local app.

These checks are still to do. I also need to run the starter bundle locally as a separate check.
