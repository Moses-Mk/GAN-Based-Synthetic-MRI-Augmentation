from PIL import Image
import os

BASE_DIR = "assets"

def load_sample_image(image_type):
    if image_type == "original":
        filename = "sample_original.jpg"
    elif image_type == "gan":
        filename = "sample_gan.png"
    else:
        raise ValueError("Invalid image type")

    path = os.path.join(BASE_DIR, filename)
    return Image.open(path)
