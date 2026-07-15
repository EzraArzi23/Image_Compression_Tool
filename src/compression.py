import os
import numpy as np

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, MiniBatchKMeans

def compress_pca(image, grayscale=False, n_components=50, resize=True, target_size=(256, 256)):
    """
    Kompresi gambar menggunakan PCA
    """
    img_matrix = image_to_matrix(image, grayscale, resize, target_size)
    original_shape = img_matrix.shape
    
    if grayscale:
        h, w = original_shape
        n_comp = min(n_components, min(h, w))
        pca = PCA(n_components=n_comp, random_state=123)
        compressed = pca.fit_transform(img_matrix)
        reconstructed = pca.inverse_transform(compressed)
        return matrix_to_image(reconstructed, original_shape), pca
    else:
        h, w, c = original_shape
        reconstructed = np.zeros_like(img_matrix)
        pca_models = []
        
        for channel in range(c):
            channel_data = img_matrix[:, :, channel]
            n_comp = min(n_components, min(channel_data.shape))
            pca = PCA(n_components=n_comp, random_state=123)
            compressed = pca.fit_transform(channel_data)
            reconstructed[:, :, channel] = pca.inverse_transform(compressed)
            pca_models.append(pca)
        
        return matrix_to_image(reconstructed, original_shape), pca_models

def compress_svd(image, grayscale=False, n_components=50, resize=True, target_size=(256, 256)):
    """
    Kompresi gambar menggunakan SVD
    """
    img_matrix = image_to_matrix(image, grayscale, resize, target_size)
    original_shape = img_matrix.shape
    
    if grayscale:
        U, s, Vt = np.linalg.svd(img_matrix, full_matrices=False)
        n_comp = min(n_components, len(s))
        U = U[:, :n_comp]
        s = s[:n_comp]
        Vt = Vt[:n_comp, :]
        reconstructed = U @ np.diag(s) @ Vt
        return matrix_to_image(reconstructed, original_shape), s
    else:
        h, w, c = original_shape
        reconstructed = np.zeros_like(img_matrix)
        singular_values = []
        
        for channel in range(c):
            channel_data = img_matrix[:, :, channel]
            U, s, Vt = np.linalg.svd(channel_data, full_matrices=False)
            n_comp = min(n_components, len(s))
            U = U[:, :n_comp]
            s = s[:n_comp]
            Vt = Vt[:n_comp, :]
            reconstructed[:, :, channel] = U @ np.diag(s) @ Vt
            singular_values.append(s)
        
        return matrix_to_image(reconstructed, original_shape), singular_values

def compress_kmeans(image, grayscale=False, n_clusters=16, resize=True, target_size=(256, 256)):
    """
    Kompresi gambar menggunakan K-Means
    """
    img_matrix = image_to_matrix(image, grayscale, resize, target_size)
    original_shape = img_matrix.shape
    
    if grayscale:
        h, w = original_shape
        pixels = img_matrix.reshape(-1, 1)
        n_clust = min(n_clusters, len(pixels))
        
        kmeans = KMeans(n_clusters=n_clust, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixels)
        centers = kmeans.cluster_centers_
        reconstructed = centers[labels].reshape(h, w)
        
        wcss = kmeans.inertia_
        total_variance = np.var(pixels) * len(pixels)
        bcss = total_variance - wcss
        explained_variance = (bcss / total_variance) * 100 if total_variance > 0 else 0
        
        return matrix_to_image(reconstructed, original_shape), {
            'kmeans': kmeans,
            'wcss': wcss,
            'bcss': bcss,
            'explained_variance': explained_variance,
            'labels': labels,
            'centers': centers
        }
    else:
        h, w, c = original_shape
        pixels = img_matrix.reshape(-1, c)
        n_clust = min(n_clusters, len(pixels))

        kmeans = MiniBatchKMeans(n_clusters=n_clust, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixels)
        centers = kmeans.cluster_centers_
        reconstructed = centers[labels].reshape(h, w, c)
        
        wcss = kmeans.inertia_
        total_variance = np.sum((pixels - np.mean(pixels, axis=0)) ** 2)
        bcss = total_variance - wcss
        explained_variance = (bcss / total_variance) * 100 if total_variance > 0 else 0
        
        return matrix_to_image(reconstructed, original_shape), {
            'kmeans': kmeans,
            'wcss': wcss,
            'bcss': bcss,
            'explained_variance': explained_variance,
            'labels': labels,
            'centers': centers
        }