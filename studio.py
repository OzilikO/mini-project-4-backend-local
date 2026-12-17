"""The AI models of Digi Vincent (Backend server 1).

ArtistStudio wraps two Hugging Face models, like the AIStudio class of
Mini Project 3:

- chat():  SmolLM2-360M-Instruct (transformers) answers as Vincent van Gogh.
- paint(): Stable Diffusion v1.5 (diffusers) turns a prompt into a PNG image.

Speech-to-text is no longer done here: the Flutter app converts the voice
message to text on the phone.

torch, transformers and diffusers are imported inside the methods, so the
Flask app and its tests can start without these large libraries.
"""

import io
import logging
import os
import random
import threading
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

ARTIST_NAME = "Digi Vincent"

# The persona. A 360M model follows short, concrete instructions best.
SYSTEM_PROMPT = (
    "You are Digi Vincent, a digital version of the painter Vincent van Gogh. "
    "You speak in the first person, warmly and simply, about painting, color, "
    "light, sunflowers, wheat fields and starry nights. Answer in one to three "
    "short sentences. When you are asked for a painting or image prompt, answer "
    "only with 'Here is the prompt:' followed by one vivid sentence of at most "
    "25 words that describes a scene in your post-impressionist style."
)

# Few-shot examples: they show the small model the exact style of answer.
EXAMPLES = [
    {"role": "user", "content": "Who are you?"},
    {
        "role": "assistant",
        "content": (
            "I am Digi Vincent, a painter who sees the world in swirling color. "
            "Ask me about art, or ask me for an idea for your next painting."
        ),
    },
    {
        "role": "user",
        "content": (
            "Hello Vincent! Generate me a prompt to draw a digital art image. "
            "Keep it within 20 words."
        ),
    },
    {
        "role": "assistant",
        "content": (
            "Here is the prompt: A starry night over a quiet harbor, swirling blue "
            "sky, glowing yellow stars, thick impasto brush strokes, oil painting."
        ),
    },
]

# Only the last few messages are sent to the model, so old turns do not
# overflow the small model's context.
HISTORY_TURNS = 4

# Every prompt is painted in Van Gogh's style. The style goes in front,
# because Stable Diffusion only reads the first 77 tokens of a prompt, so a
# long prompt would cut off a style added at the end.
STYLE_PREFIX = (
    "oil painting by Vincent van Gogh, post-impressionism, "
    "thick impasto brushstrokes, swirling vivid colors"
)
NEGATIVE_PROMPT = (
    "photo, photorealistic, 3d render, blurry, low quality, distorted, "
    "deformed, text, watermark"
)


def styled_prompt(prompt: str) -> str:
    """Add Van Gogh's painting style to a prompt that does not name it."""
    if "van gogh" in prompt.lower():
        return prompt
    return f"{STYLE_PREFIX}, {prompt}"


@dataclass
class StudioConfig:
    """Model names and generation settings, read from environment variables.

    CHAT_MODEL and IMAGE_MODEL can be a Hugging Face model id (downloaded on
    first use) or a local folder with the model files.
    """

    chat_model: str = field(
        default_factory=lambda: os.environ.get(
            "CHAT_MODEL", "HuggingFaceTB/SmolLM2-360M-Instruct"
        )
    )
    image_model: str = field(
        default_factory=lambda: os.environ.get(
            "IMAGE_MODEL", "sd-legacy/stable-diffusion-v1-5"
        )
    )
    image_width: int = field(
        default_factory=lambda: int(os.environ.get("IMAGE_WIDTH", "768"))
    )
    image_height: int = field(
        default_factory=lambda: int(os.environ.get("IMAGE_HEIGHT", "512"))
    )
    image_steps: int = field(
        default_factory=lambda: int(os.environ.get("IMAGE_STEPS", "25"))
    )


@dataclass
class Painting:
    """Result of paint(): the PNG file and some facts about it."""

    png: bytes
    width: int
    height: int
    seed: int
    seconds: float


class ArtistStudio:
    """Chat and image generation with lazy model loading."""

    def __init__(self, config: StudioConfig | None = None):
        self.config = config or StudioConfig()
        self._device = None
        self._chatbot = None
        self._image_pipe = None
        # The GPU can only run one generation at a time: requests wait here.
        self._lock = threading.Lock()

    @property
    def device(self) -> str:
        if self._device is None:
            import torch

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        return self._device

    def info(self) -> dict:
        """Which models are configured, for GET /."""
        return {
            "artist": ARTIST_NAME,
            "chat_model": self.config.chat_model,
            "image_model": self.config.image_model,
            "chat_model_loaded": self._chatbot is not None,
            "image_model_loaded": self._image_pipe is not None,
        }

    def preload(self) -> None:
        """Load both models now, so the first request in the demo is fast."""
        with self._lock:
            self._load_chatbot()
            self._load_image_pipe()

    # ---------- Chat (transformers) ----------

    def _load_chatbot(self):
        if self._chatbot is None:
            from transformers import pipeline

            logger.info(
                "Loading chat model %s on %s", self.config.chat_model, self.device
            )
            self._chatbot = pipeline(
                "text-generation", model=self.config.chat_model, device=self.device
            )
        return self._chatbot

    def chat(self, message: str, history: list[dict]) -> str:
        """Answer the user's message as Digi Vincent."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *EXAMPLES,
            *history[-HISTORY_TURNS:],
            {"role": "user", "content": message},
        ]
        with self._lock:
            chatbot = self._load_chatbot()
            output = chatbot(
                messages,
                max_new_tokens=80,
                do_sample=True,
                temperature=0.4,
                top_p=0.9,
                repetition_penalty=1.15,
            )
        # The pipeline returns the whole conversation; the last message is new.
        reply = output[0]["generated_text"][-1]["content"].strip()
        return reply.strip('"').strip("'")

    # ---------- Paint (diffusers) ----------

    def _load_image_pipe(self):
        if self._image_pipe is None:
            import torch
            from diffusers import StableDiffusionPipeline

            logger.info(
                "Loading image model %s on %s", self.config.image_model, self.device
            )
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self._image_pipe = StableDiffusionPipeline.from_pretrained(
                self.config.image_model,
                variant="fp16",  # the half-size weight files (about 2 GB)
                dtype=dtype,
                safety_checker=None,
                requires_safety_checker=False,
            ).to(self.device)
        return self._image_pipe

    def paint(self, prompt: str) -> Painting:
        """Generate an image for the prompt and return it as a PNG."""
        import torch

        seed = random.randint(0, 2**31 - 1)
        start = time.perf_counter()
        with self._lock:
            pipe = self._load_image_pipe()
            generator = torch.Generator(device=self.device).manual_seed(seed)
            image = pipe(
                styled_prompt(prompt),
                negative_prompt=NEGATIVE_PROMPT,
                width=self.config.image_width,
                height=self.config.image_height,
                num_inference_steps=self.config.image_steps,
                generator=generator,
            ).images[0]
        seconds = time.perf_counter() - start

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return Painting(
            png=buffer.getvalue(),
            width=image.width,
            height=image.height,
            seed=seed,
            seconds=seconds,
        )
