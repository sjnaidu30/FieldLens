
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T


# ============================================================
# PARSEQ REPOSITORY CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PARSEQ_ROOT = PROJECT_ROOT.parent / "PARSeq"

if not (PARSEQ_ROOT / "strhub").is_dir():
    raise ModuleNotFoundError(
        f"PARSeq repository not found at: {PARSEQ_ROOT}"
    )

if str(PARSEQ_ROOT) not in sys.path:
    sys.path.insert(0, str(PARSEQ_ROOT))


# ============================================================
# PARSEQ RECOGNIZER
# ============================================================

class ParseqRecognizer:
    """Load and run pretrained PARSeq for display recognition."""

    def __init__(self, device: str = "cpu") -> None:
        from strhub.models.utils import load_from_checkpoint

        self.device = torch.device(device)

        self.model = load_from_checkpoint("pretrained=parseq")
        self.model = self.model.eval().to(self.device)

        self.transform = T.Compose([
            T.Resize(
                self.model.hparams.img_size,
                interpolation=T.InterpolationMode.BICUBIC,
            ),
            T.ToTensor(),
            T.Normalize(0.5, 0.5),
        ])

    def predict(
        self,
        crop: np.ndarray,
    ) -> tuple[str, list[float]]:
        """Recognize text from an OpenCV BGR display crop."""

        if (
            not isinstance(crop, np.ndarray)
            or crop.ndim != 3
            or crop.shape[2] != 3
            or 0 in crop.shape
        ):
            raise ValueError(
                "Display crop must be a non-empty BGR image."
            )

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)

        tensor = self.transform(pil_image).unsqueeze(0)
        tensor = tensor.to(self.device)

        with torch.inference_mode():
            probabilities = self.model(tensor).softmax(-1)

            predictions, token_probabilities = (
                self.model.tokenizer.decode(probabilities)
            )

        prediction = str(predictions[0])

        confidences = (
            token_probabilities[0]
            .detach()
            .cpu()
            .tolist()
        )

        return prediction, confidences
