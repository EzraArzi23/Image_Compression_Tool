import io
import os
import numpy as np

from PIL import Image

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, MiniBatchKMeans
from skimage.metrics import structural_similarity as ssim

def compute_metrics(original, compressed):
    """
    Menghitung metrik evaluasi: MSE, PSNR, SSIM, Compression Ratio
    """
    if isinstance(original, Image.Image):
        orig_arr = np.array(original)
    else:
        orig_arr = original
    
    if isinstance(compressed, Image.Image):
        comp_arr = np.array(compressed)
    else:
        comp_arr = compressed
    
    if len(orig_arr.shape) != len(comp_arr.shape):
        if len(orig_arr.shape) == 3 and len(comp_arr.shape) == 2:
            comp_arr = np.stack([comp_arr] * 3, axis=2)
        elif len(orig_arr.shape) == 2 and len(comp_arr.shape) == 3:
            comp_arr = comp_arr[:, :, 0]
    
    if orig_arr.shape != comp_arr.shape:
        if len(comp_arr.shape) == 2:
            comp_img = Image.fromarray(comp_arr.astype(np.uint8), mode='L')
        else:
            comp_img = Image.fromarray(comp_arr.astype(np.uint8), mode='RGB')
        
        comp_arr = np.array(comp_img.resize(
            (orig_arr.shape[1], orig_arr.shape[0])
        ))
    
    mse = np.mean((orig_arr - comp_arr) ** 2)
    
    if mse == 0:
        psnr = float('inf')
    else:
        max_pixel = 255.0
        psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    
    try:
        if len(orig_arr.shape) == 3:
            ssim_val = ssim(orig_arr, comp_arr, channel_axis=2, data_range=255)
        else:
            ssim_val = ssim(orig_arr, comp_arr, data_range=255)
    except:
        ssim_val = 0.0
    
    original_size = get_image_size(orig_arr)
    compressed_size = get_image_size(comp_arr)
    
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

def compute_metrics_for_range(original, compressed_list, method_name):
    """
    Menghitung metrik untuk berbagai jumlah komponen
    """
    metrics_list = []
    
    for i, comp in enumerate(compressed_list):
        metrics = compute_metrics(original, comp)
        metrics_list.append({
            'iteration': i + 1,
            'psnr': metrics['PSNR'],
            'ssim': metrics['SSIM'],
            'cr': metrics['Compression Ratio (%)']
        })
    
    return metrics_list

# ============ FUNGSI UNTUK METHOD-SPECIFIC ANALYSIS ============

def get_pca_explained_variance(image, grayscale=False, max_components=50, resize=True, target_size=(256, 256)):
    """
    Menghitung explained variance untuk PCA dengan berbagai jumlah komponen
    """
    img_matrix = image_to_matrix(image, grayscale, resize, target_size)
    
    if grayscale:
        max_comp = min(max_components, min(img_matrix.shape))
        pca = PCA(n_components=max_comp, random_state=123)
        pca.fit(img_matrix)
        explained_variance = np.cumsum(pca.explained_variance_ratio_) * 100
        return explained_variance
    else:
        # Untuk RGB, ambil rata-rata dari semua channel
        h, w, c = img_matrix.shape
        max_comp = min(max_components, min(h, w))
        all_explained = []
        
        for channel in range(c):
            channel_data = img_matrix[:, :, channel]
            pca = PCA(n_components=max_comp, random_state=123)
            pca.fit(channel_data)
            all_explained.append(np.cumsum(pca.explained_variance_ratio_) * 100)
        
        return np.mean(all_explained, axis=0)

def get_svd_energy_retained(image, grayscale=False, max_rank=50, resize=True, target_size=(256, 256)):
    """
    Menghitung energy retained untuk SVD dengan berbagai rank
    """
    img_matrix = image_to_matrix(image, grayscale, resize, target_size)
    
    if grayscale:
        U, s, Vt = np.linalg.svd(img_matrix, full_matrices=False)
        max_rank = min(max_rank, len(s))
        total_energy = np.sum(s ** 2)
        energy_retained = []
        
        for k in range(1, max_rank + 1):
            energy = np.sum(s[:k] ** 2) / total_energy * 100
            energy_retained.append(energy)
        
        return energy_retained
    else:
        # Untuk RGB, ambil rata-rata dari semua channel
        h, w, c = img_matrix.shape
        max_rank = min(max_rank, min(h, w))
        all_energy = []
        
        for channel in range(c):
            channel_data = img_matrix[:, :, channel]
            U, s, Vt = np.linalg.svd(channel_data, full_matrices=False)
            max_rank = min(max_rank, len(s))
            total_energy = np.sum(s ** 2)
            energy_retained = []
            
            for k in range(1, max_rank + 1):
                energy = np.sum(s[:k] ** 2) / total_energy * 100
                energy_retained.append(energy)
            
            all_energy.append(energy_retained)
        
        return np.mean(all_energy, axis=0)

def get_kmeans_wcss(image, grayscale=False, max_clusters=30, resize=True, target_size=(256, 256)):
    """
    Menghitung WCSS untuk K-Means dengan berbagai jumlah cluster
    """
    img_matrix = image_to_matrix(image, grayscale, resize, target_size)
    
    if grayscale:
        pixels = img_matrix.reshape(-1, 1)
        max_clust = min(max_clusters, len(pixels))
        wcss_values = []
        
        for k in range(2, max_clust + 1):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(pixels)
            wcss_values.append(kmeans.inertia_)
        
        return wcss_values
    else:
        h, w, c = img_matrix.shape
        pixels = img_matrix.reshape(-1, c)
        max_clust = min(max_clusters, len(pixels))
        wcss_values = []
        
        for k in range(2, max_clust + 1):
            kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(pixels)
            wcss_values.append(kmeans.inertia_)
        
        return wcss_values