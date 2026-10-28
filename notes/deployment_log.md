# Deployment log

Updated 28 October 2026. The three deployment attempts and agreed local route are recorded below. Some attempt dates were not recorded.

| Attempt | Recorded period | Outcome | Next step |
| --- | --- | --- | --- |
| Standard Hugging Face Gradio SDK | 11 October setup | The SDK appeared to require payment on the account. The issue was reported to Dr Kovvuri. | Try the static Gradio-Lite route suggested by the tutor. |
| Static Space with Gradio-Lite | 11 to 20 October setup | The attempted app did not load successfully. The earlier decision log also recorded browser-package limitations. | Try the tutor-suggested Gradio Space on ZeroGPU. |
| Gradio Space on ZeroGPU | Following the 20 October route change; exact attempt date not recorded | ZeroGPU also required PRO during setup. | Use the agreed local route. |

## Agreed route

Dr Kovvuri confirmed that the application can run locally because of the Hugging Face issues and that it is marked the same as a hosted Space. Local Gradio is the agreed route. Keep the original tutor confirmation with the assessment evidence.

Use the project Python 3.12 `.venv`, install the requirements and launch `python app.py`. Open the local address printed by Gradio. The README gives the setup steps.

The existing `app.py` echoes an income value. The risk model, technical explanation and applicant decline notice still need connecting for the completed local prototype.

## Remaining demonstration checks

- Launch the completed app from the documented environment and load its saved pipeline.
- Exercise an accepted record, a declined record and a known failure case.
- Check missing and invalid inputs and confirm that the explanation matches the actual prediction.
- Keep a screen recording as a demonstration backup alongside a working local app.

All demonstration checks are pending. The starter bundle also needs a separate local run.
