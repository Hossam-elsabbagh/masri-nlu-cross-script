"""Exercise the local Gradio prediction API using the saved Egyptian model."""

import sys
from pathlib import Path

from gradio_client import Client

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from demo.app import EXAMPLES, PREFERRED_MODEL, build  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    app = build()
    expected_method = "egyptian" if PREFERRED_MODEL.is_file() else "hybrid"
    try:
        _, url, _ = app.launch(
            server_name="127.0.0.1", prevent_thread_lock=True, quiet=True
        )
        client = Client(url)
        expected_scripts = ("arabic", "code_switched", "arabizi")
        for text, script in zip(EXAMPLES, expected_scripts, strict=True):
            response = client.predict(text, api_name="/predict")
            assert response["script_type"] == script
            assert response["intent"] == "CREATE_REMINDER"
            assert response["slot_method"] == expected_method
            for slot in response["slots"]:
                assert (
                    text[slot["character_start"] : slot["character_end"]]
                    == slot["text"]
                )
            normalized = {
                slot["slot_label"]: slot["normalized_value"]
                for slot in response["slots"]
            }
            assert "TASK" in normalized
            assert normalized["DATE"] == "tomorrow"
            assert normalized["TIME"] == "18:00"
            print(f"{script}: passed")
    finally:
        app.close()


if __name__ == "__main__":
    main()
