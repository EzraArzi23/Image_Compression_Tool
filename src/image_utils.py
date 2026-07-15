import io
import os
import numpy as np

from PIL import Image


def get_image_bytes(img, format="PNG"):
    """
    Mengkonversi gambar ke bytes
    """
    if isinstance(img, np.ndarray):
        if len(img.shape) == 2:
            img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode='L')
        else:
            img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode='RGB')
    elif not isinstance(img, Image.Image):
        img = Image.fromarray(np.clip(np.array(img), 0, 255).astype(np.uint8))
    
    buffered = io.BytesIO()
    img.save(buffered, format=format)
    return buffered.getvalue()

def resize_image(img, target_size=(256, 256)):
    """
    Resize gambar ke ukuran target (stretch langsung, TIDAK maintain aspect ratio).
    """
    if isinstance(img, str):
        img = Image.open(img)
    elif hasattr(img, 'read'):
        img.seek(0)
        img = Image.open(img)

    img = img.resize(target_size)
    return img

def image_to_matrix(img, grayscale=False, resize=True, target_size=(256, 256)):
    """
    Mengkonversi gambar ke matrix dengan opsi resize
    """
    if isinstance(img, str):
        img = Image.open(img)
    elif hasattr(img, 'read'):
        img.seek(0)
        img = Image.open(img)
    
    if resize:
        img = img.resize(target_size)
    
    if grayscale:
        img = img.convert('L')
        return np.array(img, dtype=np.float64)
    else:
        img = img.convert('RGB')
        return np.array(img, dtype=np.float64)

def matrix_to_image(matrix, shape=None):
    """
    Mengkonversi matrix kembali ke gambar
    """
    if shape is not None:
        if len(matrix.shape) == 1 and len(shape) > 1:
            matrix = matrix.reshape(shape)
        elif len(matrix.shape) != len(shape):
            try:
                matrix = matrix.reshape(shape)
            except:
                pass
    
    matrix = np.clip(matrix, 0, 255).astype(np.uint8)
    
    if len(matrix.shape) == 2:
        return Image.fromarray(matrix, mode='L')
    elif len(matrix.shape) == 3 and matrix.shape[2] == 3:
        return Image.fromarray(matrix, mode='RGB')
    else:
        return Image.fromarray(matrix.astype(np.uint8))
    
def get_image_size(img):
    """
    Mendapatkan ukuran gambar dalam bytes
    """
    img_file = io.BytesIO()
    pixels = np.clip(np.array(img), 0, 255).astype(np.uint8)
    mode = "RGB" if (pixels.ndim == 3 and pixels.shape[2] == 3) else "L"
    image = Image.fromarray(pixels, mode=mode)
    image.save(img_file, format="PNG")
    return img_file.tell()