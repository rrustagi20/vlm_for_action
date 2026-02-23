import base64
import os
from io import BytesIO

import cv2
import google.generativeai as genai
import numpy as np


class StateChecker:
    def __init__(self):

        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Please set GOOGLE_API_KEY environment variable")

        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel("models/gemini-2.0-flash-lite")
        self.system_prompt = (
            "You are a robotic inspection assistant. "
            "Given an image of the workspace and a user question, "
            "provide a concise factual answer about the scene."
        )

    def _encode_image(self, rgb_image: np.ndarray) -> bytes:
        if rgb_image.shape[-1] == 4:
            rgb_image = rgb_image[:, :, :3]
        bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        success, buffer = cv2.imencode(".png", bgr)
        if not success:
            raise RuntimeError("Failed to encode inspection image.")
        return buffer.tobytes()

    def inspect(self, rgb_image: np.ndarray, question: str) -> str:
        image_bytes = self._encode_image(rgb_image)
        image_part = {
            "mime_type": "image/png",
            "data": image_bytes,
        }
        prompt = f"{self.system_prompt}\n\nQuestion: {question}"
        try:
            response = self.model.generate_content([prompt, image_part])
            return response.text.strip()
        except Exception as exc:
            return f"Inspection error: {exc}"

