from PIL import Image, ImageOps
import numpy as np

def preprocess_image(image, image_size=224):
    """
    Prepare a plant image for AI model prediction.
    """

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")
    image = image.resize((image_size, image_size))

    image_array = np.array(image, dtype=np.float32) / 255.0

    return image_array


if __name__ == "__main__":
    print("AgriVision AI preprocessing module ready!")