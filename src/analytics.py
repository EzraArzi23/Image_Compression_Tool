import numpy as np
from sklearn.metrics import mean_squared_error
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
from PIL import Image
import pandas as pd

def get_image_size(img):
    """
    Mendapatkan ukuran gambar dalam bytes
    """
    if isinstance(img, str):
        # Jika path
        return os.path.getsize(img)
    else:
        # Jika PIL Image
        img_byte_arr = io.BytesIO()
        if img.mode == 'RGB':
            img.save(img_byte_arr, format='PNG')
        else:
            img.save(img_byte_arr, format='PNG')
        return len(img_byte_arr.getvalue())

def size_png(img):
    """
    Mendapatkan ukuran PNG (dengan bias)
    """
    return get_image_size(img)

def compute_metrics(original, compressed):
    """
    Menghitung metrik evaluasi: MSE, PSNR, SSIM, Compression Ratio
    """
    # Convert to numpy arrays
    if isinstance(original, Image.Image):
        orig_arr = np.array(original)
    else:
        orig_arr = original
    
    if isinstance(compressed, Image.Image):
        comp_arr = np.array(compressed)
    else:
        comp_arr = compressed
    
    # Pastikan dimensi sama
    if len(orig_arr.shape) != len(comp_arr.shape):
        # Jika berbeda dimensi, konversi
        if len(orig_arr.shape) == 3 and len(comp_arr.shape) == 2:
            # RGB vs Grayscale - konversi grayscale ke RGB
            comp_arr = np.stack([comp_arr] * 3, axis=2)
        elif len(orig_arr.shape) == 2 and len(comp_arr.shape) == 3:
            # Grayscale vs RGB - ambil satu channel
            comp_arr = comp_arr[:, :, 0]
    
    # Pastikan shape sama
    if orig_arr.shape != comp_arr.shape:
        # Resize compressed to match original
        if len(comp_arr.shape) == 2:
            comp_img = Image.fromarray(comp_arr.astype(np.uint8), mode='L')
        else:
            comp_img = Image.fromarray(comp_arr.astype(np.uint8), mode='RGB')
        
        comp_arr = np.array(comp_img.resize(
            (orig_arr.shape[1], orig_arr.shape[0])
        ))
    
    # MSE
    mse = np.mean((orig_arr - comp_arr) ** 2)
    
    # PSNR
    if mse == 0:
        psnr = float('inf')
    else:
        max_pixel = 255.0
        psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    
    # SSIM
    try:
        if len(orig_arr.shape) == 3:
            # RGB
            ssim_val = ssim(orig_arr, comp_arr, channel_axis=2, data_range=255)
        else:
            # Grayscale
            ssim_val = ssim(orig_arr, comp_arr, data_range=255)
    except:
        # Fallback jika ada error
        ssim_val = 0.0
    
    # Compression Ratio - Note: menggunakan PNG format (ada bias)
    original_size = size_png(Image.fromarray(orig_arr.astype(np.uint8)))
    compressed_size = size_png(Image.fromarray(comp_arr.astype(np.uint8)))
    
    # CR: (1 - compressed_size/original_size) * 100
    if original_size > 0:
        compression_ratio = (1 - compressed_size / original_size) * 100
    else:
        compression_ratio = 0
    
    return {
        'MSE': mse,
        'PSNR': psnr,
        'SSIM': ssim_val,
        'Compression Ratio (%)': compression_ratio,
        'Original Size (KB)': original_size / 1024,
        'Compressed Size (KB)': compressed_size / 1024
    }