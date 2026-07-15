import os
import cv2
import numpy as np

from sklearn.decomposition import PCA
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans

from PIL import Image

def resize_image(img, target_size=(256, 256)):
    """
    Resize gambar ke ukuran target dengan maintain aspect ratio
    """
    if isinstance(img, str):
        img = Image.open(img)
    elif hasattr(img, 'read'):
        img.seek(0)
        img = Image.open(img)
    
    # Resize dengan maintain aspect ratio
    img.thumbnail(target_size, Image.Resampling.LANCZOS)
    return img

def image_to_matrix(img, grayscale=False, resize=True, target_size=(256, 256)):
    """
    Mengkonversi gambar ke matrix dengan opsi resize
    """
    # Jika input adalah string (path)
    if isinstance(img, str):
        img = Image.open(img)
    # Jika input adalah UploadedFile
    elif hasattr(img, 'read'):
        img.seek(0)
        img = Image.open(img)
    # Jika sudah PIL Image, langsung digunakan
    
    # Resize jika diperlukan
    if resize:
        img.thumbnail(target_size, Image.Resampling.LANCZOS)
    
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
        # Pastikan shape sesuai
        if len(matrix.shape) == 1 and len(shape) > 1:
            matrix = matrix.reshape(shape)
        elif len(matrix.shape) != len(shape):
            # Jika dimensi berbeda, reshape sesuai
            try:
                matrix = matrix.reshape(shape)
            except:
                # Jika tidak bisa reshape, gunakan shape asli
                pass
    
    # Clip values to valid range
    matrix = np.clip(matrix, 0, 255).astype(np.uint8)
    
    if len(matrix.shape) == 2:
        return Image.fromarray(matrix, mode='L')
    elif len(matrix.shape) == 3 and matrix.shape[2] == 3:
        return Image.fromarray(matrix, mode='RGB')
    else:
        # Fallback
        return Image.fromarray(matrix.astype(np.uint8))

def compress_pca(image, grayscale=False, n_components=50, resize=True, target_size=(256, 256)):
    """
    Kompresi gambar menggunakan PCA
    """
    img_matrix = image_to_matrix(image, grayscale, resize, target_size)
    original_shape = img_matrix.shape
    
    if grayscale:
        # Untuk grayscale (2D)
        h, w = original_shape
        n_comp = min(n_components, min(h, w))
        pca = PCA(n_components=n_comp)
        compressed = pca.fit_transform(img_matrix)
        reconstructed = pca.inverse_transform(compressed)
        return matrix_to_image(reconstructed, original_shape)
    else:
        # Untuk RGB (3D)
        h, w, c = original_shape
        reconstructed = np.zeros_like(img_matrix)
        
        for channel in range(c):
            channel_data = img_matrix[:, :, channel]
            n_comp = min(n_components, min(channel_data.shape))
            pca = PCA(n_components=n_comp)
            compressed = pca.fit_transform(channel_data)
            reconstructed[:, :, channel] = pca.inverse_transform(compressed)
        
        return matrix_to_image(reconstructed, original_shape)

def compress_svd(image, grayscale=False, n_components=50, resize=True, target_size=(256, 256)):
    """
    Kompresi gambar menggunakan SVD
    """
    img_matrix = image_to_matrix(image, grayscale, resize, target_size)
    original_shape = img_matrix.shape
    
    if grayscale:
        # Untuk grayscale (2D)
        U, s, Vt = np.linalg.svd(img_matrix, full_matrices=False)
        n_comp = min(n_components, len(s))
        U = U[:, :n_comp]
        s = s[:n_comp]
        Vt = Vt[:n_comp, :]
        reconstructed = U @ np.diag(s) @ Vt
        return matrix_to_image(reconstructed, original_shape)
    else:
        # Untuk RGB (3D)
        h, w, c = original_shape
        reconstructed = np.zeros_like(img_matrix)
        
        for channel in range(c):
            channel_data = img_matrix[:, :, channel]
            U, s, Vt = np.linalg.svd(channel_data, full_matrices=False)
            n_comp = min(n_components, len(s))
            U = U[:, :n_comp]
            s = s[:n_comp]
            Vt = Vt[:n_comp, :]
            reconstructed[:, :, channel] = U @ np.diag(s) @ Vt
        
        return matrix_to_image(reconstructed, original_shape)

def compress_kmeans(image, grayscale=False, n_clusters=16, resize=True, target_size=(256, 256)):
    """
    Kompresi gambar menggunakan K-Means
    """
    img_matrix = image_to_matrix(image, grayscale, resize, target_size)
    original_shape = img_matrix.shape
    
    if grayscale:
        # Untuk grayscale (2D)
        h, w = original_shape
        pixels = img_matrix.reshape(-1, 1)
        n_clust = min(n_clusters, len(pixels))
        
        kmeans = KMeans(n_clusters=n_clust, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixels)
        centers = kmeans.cluster_centers_
        reconstructed = centers[labels].reshape(h, w)
        
        return matrix_to_image(reconstructed, original_shape)
    else:
        # Untuk RGB (3D)
        h, w, c = original_shape
        pixels = img_matrix.reshape(-1, c)
        n_clust = min(n_clusters, len(pixels))
        
        kmeans = KMeans(n_clusters=n_clust, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixels)
        centers = kmeans.cluster_centers_
        reconstructed = centers[labels].reshape(h, w, c)
        
        return matrix_to_image(reconstructed, original_shape)