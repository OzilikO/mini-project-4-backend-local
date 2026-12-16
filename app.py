"""Backend server 1 of Digi Vincent: a Flask API on the local computer.

The Flutter app on the phone calls it over the home Wi-Fi, at the computer's
local IP address (http://192.168.x.x:5000):

    GET  /            -> which artist and models are running
    POST /api/chat    -> {"message": "...", "history": [...]} -> {"reply": "..."}
    POST /api/paint   -> {"prompt": "..."} -> the painted image as a PNG file

Run it with:  python app.py   (see run.ps1 for the local model folders)
"""

import logging
import os

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from studio import ARTIST_NAME, ArtistStudio

MAX_TEXT_LENGTH = 500  # characters, for a chat message or a prompt

logging.basicConfig(
    level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger("backend-local")


def clean_history(history) -> list[dict]:
    """Keep only well-formed {"role": "user"|"assistant", "content": str} items."""
    if not isinstance(history, list):
        return []
    return [
        {"role": item["role"], "content": item["content"]}
        for item in history
        if isinstance(item, dict)
        and item.get("role") in ("user", "assistant")
        and isinstance(item.get("content"), str)
    ]


def read_text(data: dict, key: str) -> str | None:
    """The trimmed text in data[key], or None if it is missing or too long."""
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    return value if len(value) <= MAX_TEXT_LENGTH else None


def create_app(studio: ArtistStudio | None = None) -> Flask:
    """Build the Flask app. Tests pass a fake studio instead of the real models."""
    app = Flask(__name__)
    studio = studio or ArtistStudio()

    @app.errorhandler(HTTPException)
    def json_error(error):
        """Return errors (404, 405, ...) as JSON instead of HTML pages."""
        return jsonify({"error": error.description}), error.code

    @app.get("/")
    def service_info():
        return jsonify({"service": "backend-local", **studio.info()})

    @app.post("/api/chat")
    def chat():
        data = request.get_json(silent=True) or {}
        message = read_text(data, "message")
        if message is None:
            return jsonify(
                {"error": f"Send a message of 1-{MAX_TEXT_LENGTH} characters."}
            ), 400

        history = clean_history(data.get("history", []))
        logger.info("chat from %s: %r", request.remote_addr, message)
        reply = studio.chat(message, history)
        logger.info("%s replied: %r", ARTIST_NAME, reply)
        return jsonify({"reply": reply, "artist": ARTIST_NAME})

    @app.post("/api/paint")
    def paint():
        data = request.get_json(silent=True) or {}
        prompt = read_text(data, "prompt")
        if prompt is None:
            return jsonify(
                {"error": f"Send a prompt of 1-{MAX_TEXT_LENGTH} characters."}
            ), 400

        logger.info("paint from %s: %r", request.remote_addr, prompt)
        painting = studio.paint(prompt)
        logger.info(
            "painted %dx%d in %.1f s (seed %d)",
            painting.width,
            painting.height,
            painting.seconds,
            painting.seed,
        )
        # The image is sent as a normal PNG file. Facts about it go in headers.
        return (
            painting.png,
            200,
            {
                "Content-Type": "image/png",
                "X-Image-Resolution": f"{painting.width}x{painting.height}",
                "X-Generation-Seconds": f"{painting.seconds:.1f}",
                "X-Seed": str(painting.seed),
            },
        )

    return app


if __name__ == "__main__":
    studio = ArtistStudio()
    if os.environ.get("PRELOAD_MODELS", "1") == "1":
        logger.info("Loading the models before the server starts...")
        studio.preload()

    # host 0.0.0.0 = accept connections from other devices on the network
    # (the phone), not only from this computer. threaded=True lets a chat
    # request be received while an image is being painted.
    port = int(os.environ.get("PORT", "5000"))
    create_app(studio).run(host="0.0.0.0", port=port, threaded=True)
