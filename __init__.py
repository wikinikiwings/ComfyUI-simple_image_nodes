from .pass_through_node import NODE_CLASS_MAPPINGS as PASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS as PASS_NAMES
from .image_crop_from_coords import ImageCropFromCoords

NODE_CLASS_MAPPINGS = {
    **PASS_MAPPINGS,
    "ImageCropFromCoords": ImageCropFromCoords,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    **PASS_NAMES,
    "ImageCropFromCoords": "Image Crop From Coordinates",
}
