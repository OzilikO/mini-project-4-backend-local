# mini-project-4-backend-local

Backend server 1 of **EE471 Mini Project 4: Digi Vincent**.

A Flask API that runs on the local computer and gives the Flutter app its
two AI features, with the models of Mini Project 3:

- **Chat:** `HuggingFaceTB/SmolLM2-360M-Instruct` (transformers) answers as
  Digi Vincent, a digital Vincent van Gogh. Asked for a painting idea, he
  answers `Here is the prompt: ...`.
- **Paint:** `sd-legacy/stable-diffusion-v1-5` (diffusers) paints a 768x512
  image from a prompt, on the GPU if there is one.

Speech-to-text moved to the Flutter app (the phone converts the voice message
to text), so Whisper is no longer needed here.

## Endpoints

| Method | URL | Request (JSON) | Response |
|---|---|---|---|
| GET | `/` | none | Artist and model names |
| POST | `/api/chat` | `{"message": "Hello!", "history": [{"role": "user", "content": "..."}]}` | `{"reply": "...", "artist": "Digi Vincent"}` |
| POST | `/api/paint` | `{"prompt": "A starry night over a harbor"}` | The image as `image/png`. Headers: `X-Image-Resolution`, `X-Generation-Seconds`, `X-Seed` |

Invalid input returns status 400 with `{"error": "..."}`.

```bash
curl -X POST http://192.168.1.39:5000/api/chat -H "Content-Type: application/json" -d "{\"message\": \"Who are you?\"}"
curl -X POST http://192.168.1.39:5000/api/paint -H "Content-Type: application/json" -d "{\"prompt\": \"Sunflowers in a blue vase\"}" -o painting.png
```

## Setup (Windows, NVIDIA GPU)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cu134 torch
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

```powershell
.\run.ps1
```

`run.ps1` points the server to the model folders in `D:\EE\models` (no
download), prints the address the phone must use (`http://192.168.x.x:5000`)
and starts the server on all network interfaces (`0.0.0.0`), port 5000. Both
models are loaded before the server starts, so the first request is fast.

The phone and the computer must be on the same network, and Windows Firewall
must allow incoming connections on TCP port 5000 (private network).

Settings (environment variables):

| Variable | Default |
|---|---|
| `CHAT_MODEL` | `HuggingFaceTB/SmolLM2-360M-Instruct` (or a local folder) |
| `IMAGE_MODEL` | `sd-legacy/stable-diffusion-v1-5` (or a local folder) |
| `IMAGE_WIDTH`, `IMAGE_HEIGHT`, `IMAGE_STEPS` | `768`, `512`, `25` |
| `PORT` | `5000` |
| `PRELOAD_MODELS` | `1` (set `0` to load the models on the first request) |

## Tests and lint

The tests replace the models with a fake studio, so they need no GPU.

```bash
pytest
ruff check . && ruff format --check .
```

GitHub Actions runs the same checks on every pull request (`CI Linting`).

## Code layout

```
app.py       Flask app: routes, input checks, JSON errors, logging
studio.py    ArtistStudio: loads the models and runs chat() and paint()
run.ps1      Starts the server with the local model folders
tests/       API tests with a fake studio
```
