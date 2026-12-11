import argparse
import json
import os
from pathlib import Path

import gradio as gr
import joblib

from masrinlu.cli import output_prediction


EXAMPLES = json.loads(
    Path(__file__).with_name("examples.json").read_text(encoding="utf-8")
)
PREFERRED_MODEL = Path("outputs/full/egyptian/improved/baseline.joblib")
DEFAULT_MODEL = Path("outputs/full/egyptian/raw/baseline.joblib")


def build(model_path=None):
    if model_path is None:
        model_path = PREFERRED_MODEL if PREFERRED_MODEL.is_file() else DEFAULT_MODEL
    if not model_path.is_file():
        raise FileNotFoundError(f"Train the baseline to create {model_path}")
    model = joblib.load(model_path)
    slot_method = "egyptian" if "egyptian_profile" in model else "hybrid"

    def interpret(text):
        try:
            return output_prediction(model, text, slot_method)
        except ValueError as error:
            raise gr.Error(str(error)) from error

    with gr.Blocks(title="MasriNLU", theme=gr.themes.Soft()) as app:
        gr.Markdown("# MasriNLU")
        gr.Markdown(
            "Egyptian Arabic intent recognition and exact-span slot extraction."
        )
        examples = gr.Dropdown(EXAMPLES, label="Example request", value=EXAMPLES[0])
        request = gr.Textbox(label="Request", value=EXAMPLES[0], lines=3)
        predict = gr.Button("Predict", variant="primary")
        result = gr.JSON(label="Interpretation")
        examples.change(
            lambda text: text, inputs=examples, outputs=request, api_name=False
        )
        predict.click(interpret, inputs=request, outputs=result, api_name="predict")
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    build(args.model).launch(
        server_name="127.0.0.1", server_port=args.port, share=False
    )


if __name__ == "__main__":
    main()
