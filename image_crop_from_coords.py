import ast
from typing import List, Tuple

import torch


class ImageCropFromCoords:
    """Crop an RGB image into sub‑images based on a fixed **[[[x1,y1,x2,y2], …]]]
    coordinate format** and return them as an *image list*.

    The node purposely supports **exactly one** input format for coordinates:

    ```text
    [[[x1, y1, x2, y2], [x1', y1', x2', y2'], ...]]
    ```

    * The triple brackets are **required** (they come straight from your model
      output) and the parser simply unwraps the outer singleton list.
    * No ﬂat lists, no PyTorch tensor wrappers, no dtype/device metadata – just
      the literal string above.
    """

    # ─────────────────────────── UI definitions ───────────────────────────
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "coordinates": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "[[[0, 0, 64, 64]]]",
                        "placeholder": "[[[x1, y1, x2, y2], ...]]",
                    },
                ),
                "image": ("IMAGE",),
            }
        }

    RETURN_TYPES   = ("IMAGE",)
    RETURN_NAMES   = ("images_list",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION       = "crop"
    CATEGORY       = "Image/Cropping"

    # ────────────────────── coordinate parsing (very strict) ──────────────
    def _parse_coordinates(self, raw: str) -> List[Tuple[int, int, int, int]]:
        try:
            coords = ast.literal_eval(raw.strip())  # safe eval of Python literal
        except Exception as e:
            raise ValueError(
                "`coordinates` must be a valid Python list literal of the form [[[x1, y1, x2, y2], …]]."
            ) from e

        # Expect outer singleton list → unwrap one level
        if not (isinstance(coords, list) and len(coords) == 1):
            raise ValueError("Outer list must contain exactly one element (triple‑bracket format).")

        boxes = coords[0]
        if not boxes:
            raise ValueError("No bounding boxes supplied.")

        parsed: List[Tuple[int, int, int, int]] = []
        for box in boxes:
            if not (isinstance(box, (list, tuple)) and len(box) == 4):
                raise ValueError(
                    "Each bounding box must be a list of four numbers: [x1, y1, x2, y2]."
                )
            x1, y1, x2, y2 = [int(round(float(v))) for v in box]
            parsed.append((x1, y1, x2, y2))
        return parsed

    # ───────────────────────────── main op ────────────────────────────────
    def crop(self, coordinates: str, image: torch.Tensor):  # type: ignore[override]
        boxes = self._parse_coordinates(coordinates)

        # Ensure image is channel‑last H×W×3 (Comfy default is 1×H×W×3)
        if image.dim() == 4:  # batch
            if image.shape[0] != 1:
                raise ValueError("Only single images supported (batch size 1).")
            img = image[0]
        else:
            img = image

        if img.shape[-1] != 3:
            # maybe channel‑first 3×H×W → convert
            if img.shape[0] == 3 and img.dim() == 3:
                img = img.permute(1, 2, 0)
            else:
                raise ValueError("`image` must be RGB (3 channels).")

        H, W = img.shape[:2]
        crops = []
        for x1, y1, x2, y2 in boxes:
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            if x2 <= x1 or y2 <= y1:
                continue  # skip invalid
            crop = img[y1:y2, x1:x2, :].clone().unsqueeze(0)  # 1×h×w×3
            crops.append(crop)

        if not crops:
            raise RuntimeError("All bounding boxes were invalid or outside the image.")

        return (crops,)


__all__ = ["ImageCropFromCoords"]
