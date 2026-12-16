"""Local Gradio demo comparing regex and model redaction."""

import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_HUB_KERNELS"] = "NO"

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import gradio as gr

from pii_demo.model_redactor import ModelRedactor
from pii_demo.regex_redactor import find_spans as regex_spans
from pii_demo.regex_redactor import redact as regex_redact
from pii_demo.spans import combine_spans, expansion_note, redact_text

COLORS = {
    "NAME": "#f4c7c3",
    "EMAIL": "#c9daf8",
    "PHONE": "#d9ead3",
    "ADDRESS": "#fff2cc",
    "DATE": "#d9d2e9",
    "ID_NUMBER": "#fce5cd",
    "FINANCIAL": "#d0e0e3",
    "USERNAME": "#ead1dc",
}

MAX_CHARS = 20000
MODEL = None
MODEL_ERROR = None


def get_model():
    global MODEL, MODEL_ERROR
    if MODEL is None and MODEL_ERROR is None:
        try:
            MODEL = ModelRedactor(ROOT / "models" / "pii-deberta")
        except Exception as exc:
            MODEL_ERROR = f"The local model could not be loaded: {exc}"
    if MODEL is None:
        raise RuntimeError(MODEL_ERROR or "The local model could not be loaded.")
    return MODEL


def highlighted(text, spans):
    parts = []
    cursor = 0
    for span in sorted(spans, key=lambda item: item["start"]):
        if span["start"] < cursor:
            continue
        parts.append((text[cursor : span["start"]], None))
        parts.append((f"[{span['label']}] {text[span['start'] : span['end']]}", span["label"]))
        cursor = span["end"]
    parts.append((text[cursor:], None))
    return parts


def compare(text):
    text = text or ""
    if len(text) > MAX_CHARS:
        message = f"Text is longer than {MAX_CHARS} characters. Paste a shorter passage."
        return [], [], message, message, message
    try:
        regex_found = regex_spans(text)
        model_found = get_model().find_spans(text)
        combined = combine_spans(text, model_found, regex_found)
        return (
            highlighted(text, regex_found),
            highlighted(text, model_found),
            regex_redact(text, regex_found),
            redact_text(text, combined),
            expansion_note(model_found),
        )
    except Exception as exc:
        message = str(exc)
        return [], [], message, message, message


def legend_html():
    chips = []
    for label, color in COLORS.items():
        chips.append(
            f'<span style="background:{color};padding:2px 8px;margin:2px;'
            f'border-radius:4px;display:inline-block">{label}</span>'
        )
    return "<div>" + "".join(chips) + "</div>"


def build():
    with gr.Blocks(title="Offline PII redaction", analytics_enabled=False) as demo:
        gr.Markdown(
            "# Offline PII redaction\n"
            "Paste text and compare a hand-written regex redactor with the fine-tuned model. "
            "Coloured spans are the values each method would redact. "
            "The combined output replaces model spans and high-precision regex matches "
            "with class tags, and covers text longer than one model window."
        )
        gr.HTML(legend_html())
        source = gr.Textbox(label="Text", lines=8, placeholder="Paste an email, note, or ticket.")
        button = gr.Button("Redact")
        with gr.Row():
            regex_out = gr.HighlightedText(label="Regex", combine_adjacent=False, color_map=COLORS)
            model_out = gr.HighlightedText(label="Fine-tuned model", combine_adjacent=False, color_map=COLORS)
        with gr.Row():
            regex_text = gr.Textbox(label="Regex redacted text", lines=6)
            combined_text = gr.Textbox(label="Model and regex redacted text", lines=6)
        note = gr.Markdown()
        outputs = [regex_out, model_out, regex_text, combined_text, note]
        button.click(compare, inputs=source, outputs=outputs)
        source.submit(compare, inputs=source, outputs=outputs)
        gr.Markdown(
            "This app listens on localhost only. From your laptop, run:\n\n"
            "`ssh -L 7861:127.0.0.1:7861 <user>@<host>`\n\n"
            "Then open http://127.0.0.1:7861"
        )
    return demo


if __name__ == "__main__":
    print("Open the demo through an SSH tunnel:")
    print("ssh -L 7861:127.0.0.1:7861 <user>@<host>")
    print("Then visit http://127.0.0.1:7861")
    build().launch(
        server_name="127.0.0.1",
        server_port=7861,
        share=False,
        inbrowser=False,
    )
