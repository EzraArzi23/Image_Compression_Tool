# app.py
import streamlit as st
import numpy as np
from PIL import Image
import io
import os
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, MiniBatchKMeans
from skimage.metrics import structural_similarity as ssim
import matplotlib.pyplot as plt
import seaborn as sns
import time
import pandas as pd
import base64

# ============ FUNGSI UTAMA ============

# Mapping label metode (yang tampil di UI) -> key internal di metrics_data/images/models.
# PENTING: jangan pakai .lower() langsung untuk "K-Means", karena hasilnya "k-means"
# (dengan strip) sementara key yang dipakai di seluruh kode adalah "kmeans" (tanpa strip).
METHOD_KEY_MAP = {
    "PCA": "pca",
    "SVD": "svd",
    "K-Means": "kmeans"
}

# ============ FUNGSI DOWNLOAD ============

def get_image_download_link(img, filename, text):
    """
    Membuat link download untuk gambar
    """
    if isinstance(img, np.ndarray):
        if len(img.shape) == 2:
            img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode='L')
        else:
            img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode='RGB')
    elif not isinstance(img, Image.Image):
        img = Image.fromarray(np.clip(np.array(img), 0, 255).astype(np.uint8))
    
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    
    # Tentukan warna berdasarkan metode
    colors = {
        'pca': '#FF6B6B',
        'svd': '#4ECDC4',
        'kmeans': '#45B7D1'
    }
    color = colors.get(filename.split('_')[0].lower(), '#3498DB')
    
    href = f'''
    <div style="text-align: center; margin: 5px 0;">
        <a href="data:image/png;base64,{img_str}" download="{filename}" 
           style="background-color: {color}; color: white; padding: 8px 20px; 
                  text-decoration: none; border-radius: 5px; display: inline-block;
                  font-weight: bold; border: none; cursor: pointer; transition: all 0.3s;">
            ⬇️ {text}
        </a>
    </div>
    '''
    return href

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

def get_download_button(img, filename, text, key_prefix=""):
    """
    Membuat tombol download menggunakan st.download_button
    """
    if isinstance(img, np.ndarray):
        if len(img.shape) == 2:
            img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode='L')
        else:
            img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), mode='RGB')
    elif not isinstance(img, Image.Image):
        img = Image.fromarray(np.clip(np.array(img), 0, 255).astype(np.uint8))
    
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_bytes = buffered.getvalue()
    
    return st.download_button(
        label=f"⬇️ {text}",
        data=img_bytes,
        file_name=filename,
        mime="image/png",
        key=f"{key_prefix}_{filename}"
    )

# ============ FUNGSI UTAMA LAINNYA ============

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

def size_png(img):
    """
    Mendapatkan ukuran PNG (dengan bias)
    """
    return get_image_size(img)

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

# ============ STREAMLIT APP ============

st.set_page_config(
    page_title="Image Compression Tool",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.title("🖼️ Image Compression Tool")
st.markdown("### PCA, SVD, dan K-Means")

# ============ VIEW MODE SELECTOR ============
view_mode = st.radio(
    "Pilih Mode Tampilan:",
    ["Comparison", "Single Method"],
    horizontal=True,
    key="radio_view_mode"
)

# Layout: 2 columns - Input di kiri, Result di kanan
col_left, col_right = st.columns([0.25, 0.75])

# ============ LEFT COLUMN - INPUT ============
with col_left:
    st.markdown("## 📤 Input")
    
    # Upload image
    uploaded_file = st.file_uploader(
        "Upload Image",
        type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
        help="Upload gambar yang ingin dikompresi",
        key="uploader_image"
    )
    
    if uploaded_file is not None:
        # Parameters
        st.markdown("---")
        
        enable_resize = st.checkbox(
            "Auto-Resize", 
            value=True,
            help="Resize gambar untuk mempercepat kompresi",
            key="checkbox_resize"
        )
        
        if enable_resize:
            resize_size = st.selectbox(
                "Target Size",
                options=[(128, 128), (256, 256), (512, 512), (1024, 1024)],
                format_func=lambda x: f"{x[0]}x{x[1]}",
                index=1,
                key="select_resize_size"
            )
        else:
            resize_size = None
        
        grayscale = st.checkbox(
            "Grayscale", 
            value=False, 
            help="Konversi ke grayscale",
            key="checkbox_grayscale"
        )
        
        # Parameters based on view mode
        if view_mode == "Comparison":
            pca_components = st.number_input(
                "PCA Components", 
                min_value=1, 
                max_value=200, 
                value=50, 
                step=5,
                key="num_pca_components"
            )
            
            svd_components = st.number_input(
                "SVD Components", 
                min_value=1, 
                max_value=200, 
                value=50, 
                step=5,
                key="num_svd_components"
            )
            
            kmeans_clusters = st.number_input(
                "K-Means Clusters", 
                min_value=2, 
                max_value=64, 
                value=16, 
                step=1,
                key="num_kmeans_clusters"
            )
        else:  # Single Method
            selected_method = st.selectbox(
                "Metode",
                ["PCA", "SVD", "K-Means"],
                key="select_single_method"
            )
            
            if selected_method == "PCA":
                pca_components = st.number_input(
                    "Components", 
                    min_value=1, 
                    max_value=200, 
                    value=50, 
                    step=5,
                    key="num_pca_components_single"
                )
                svd_components = 50
                kmeans_clusters = 16
                
            elif selected_method == "SVD":
                svd_components = st.number_input(
                    "Components", 
                    min_value=1, 
                    max_value=200, 
                    value=50, 
                    step=5,
                    key="num_svd_components_single"
                )
                pca_components = 50
                kmeans_clusters = 16
                
            else:  # K-Means
                kmeans_clusters = st.number_input(
                    "Clusters", 
                    min_value=2, 
                    max_value=64, 
                    value=16, 
                    step=1,
                    key="num_kmeans_clusters_single"
                )
                pca_components = 50
                svd_components = 50
        
        # Compress button
        st.markdown("---")
        compress_btn = st.button(
            "🚀 Compress", 
            type="primary", 
            use_container_width=True,
            key="button_compress"
        )

# ============ RIGHT COLUMN - RESULTS ============
with col_right:
    st.markdown("## 📊 Results")
    
    if uploaded_file is not None and compress_btn:
        try:
            with st.spinner("Compressing..."):
                start_time = time.time()
                
                target_size = resize_size if enable_resize else None
                
                original = Image.open(uploaded_file)
                # Apply grayscale jika diperlukan
                if grayscale:
                    original = original.convert("L")
                
                # Apply resize jika diperlukan
                if enable_resize and target_size:
                    original = original.resize(target_size)

                img_matrix = image_to_matrix(original, grayscale, enable_resize, target_size)
                
                # Compress with all methods
                pca_result = compress_pca(
                    uploaded_file, grayscale, pca_components, 
                    enable_resize, target_size
                )
                pca_img = pca_result[0]
                pca_model = pca_result[1]
                
                svd_result = compress_svd(
                    uploaded_file, grayscale, svd_components,
                    enable_resize, target_size
                )
                svd_img = svd_result[0]
                svd_singular = svd_result[1]
                
                kmeans_result = compress_kmeans(
                    uploaded_file, grayscale, kmeans_clusters,
                    enable_resize, target_size
                )
                kmeans_img = kmeans_result[0]
                kmeans_info = kmeans_result[1]
                
                st.session_state['images'] = {
                    'original': original,
                    'pca': pca_img,
                    'svd': svd_img,
                    'kmeans': kmeans_img
                }
                st.session_state['models'] = {
                    'pca': pca_model,
                    'svd': svd_singular,
                    'kmeans': kmeans_info
                }
                st.session_state['params'] = {
                    'pca_components': pca_components,
                    'svd_components': svd_components,
                    'kmeans_clusters': kmeans_clusters,
                    'grayscale': grayscale,
                    'target_size': target_size,
                    'enable_resize': enable_resize
                }
                
                # Hitung metrics untuk semua metode
                with st.spinner("Calculating metrics..."):
                    metrics_data = {}
                    for name, img in st.session_state['images'].items():
                        if name != 'original':
                            metrics = compute_metrics(st.session_state['images']['original'], img)
                            metrics_data[name] = metrics
                    
                    # Pastikan semua metode ada
                    for method in ['pca', 'svd', 'kmeans']:
                        if method not in metrics_data:
                            if method in st.session_state['images']:
                                metrics = compute_metrics(
                                    st.session_state['images']['original'], 
                                    st.session_state['images'][method]
                                )
                                metrics_data[method] = metrics
                    
                    st.session_state['metrics_data'] = metrics_data
                    st.session_state['metrics_computed'] = True
                
                st.session_state['processing_time'] = time.time() - start_time
                
                st.success(f"✅ Completed in {st.session_state['processing_time']:.2f}s")
                
        except Exception as e:
            st.error(f"Error: {str(e)}")
            st.exception(e)
    
    # ============ TAMPILKAN GAMBAR HASIL ============
    if 'images' in st.session_state:
        images = st.session_state['images']
        params = st.session_state['params']
        
        # Pastikan metrics_data ada
        if not st.session_state.get('metrics_computed', False):
            with st.spinner("Calculating metrics..."):
                metrics_data = {}
                for name, img in images.items():
                    if name != 'original':
                        metrics = compute_metrics(images['original'], img)
                        metrics_data[name] = metrics
                
                # Pastikan semua metode ada
                for method in ['pca', 'svd', 'kmeans']:
                    if method not in metrics_data:
                        if method in images:
                            metrics = compute_metrics(images['original'], images[method])
                            metrics_data[method] = metrics
                
                st.session_state['metrics_data'] = metrics_data
                st.session_state['metrics_computed'] = True
        
        metrics_data = st.session_state['metrics_data']
        
        # GAMBAR HASIL
        if view_mode == "Comparison":
            col_img1, col_img2 = st.columns(2)
            with col_img1:
                st.image(images['original'], caption="Original", use_container_width=True)
            with col_img2:
                st.image(images['pca'], caption=f"PCA (n={params['pca_components']})", use_container_width=True)
            
            col_img3, col_img4 = st.columns(2)
            with col_img3:
                st.image(images['svd'], caption=f"SVD (n={params['svd_components']})", use_container_width=True)
            with col_img4:
                st.image(images['kmeans'], caption=f"K-Means (k={params['kmeans_clusters']})", use_container_width=True)
            
            # ============ TOMBOL DOWNLOAD UNTUK COMPARISON ============
            st.markdown("---")
            st.markdown("### 📥 Download Results")
            
            # Create 3 columns for download buttons
            col_dl1, col_dl2, col_dl3 = st.columns(3)
            
            with col_dl1:
                if get_download_button(
                    images['pca'], 
                    f"pca_compressed_n{params['pca_components']}.png",
                    "Download PCA",
                    key_prefix="dl_pca"
                ):
                    st.success("✅ Download started!")
            
            with col_dl2:
                if get_download_button(
                    images['svd'], 
                    f"svd_compressed_n{params['svd_components']}.png",
                    "Download SVD",
                    key_prefix="dl_svd"
                ):
                    st.success("✅ Download started!")
            
            with col_dl3:
                if get_download_button(
                    images['kmeans'], 
                    f"kmeans_compressed_k{params['kmeans_clusters']}.png",
                    "Download K-Means",
                    key_prefix="dl_kmeans"
                ):
                    st.success("✅ Download started!")
            
        else:
            selected_method = st.session_state.get('select_single_method', 'PCA')
            method_key = METHOD_KEY_MAP.get(selected_method, selected_method.lower())
            
            col_img1, col_img2 = st.columns(2)
            with col_img1:
                st.image(images['original'], caption="Original", use_container_width=True)
            with col_img2:
                if method_key == 'pca':
                    st.image(images['pca'], caption=f"PCA (n={params['pca_components']})", use_container_width=True)
                elif method_key == 'svd':
                    st.image(images['svd'], caption=f"SVD (n={params['svd_components']})", use_container_width=True)
                else:
                    st.image(images['kmeans'], caption=f"K-Means (k={params['kmeans_clusters']})", use_container_width=True)
            
            # ============ TOMBOL DOWNLOAD UNTUK SINGLE METHOD ============
            st.markdown("---")
            st.markdown("### 📥 Download Result")
            
            # Tentukan gambar dan nama file berdasarkan metode
            if method_key == 'pca':
                download_img = images['pca']
                filename = f"pca_compressed_n{params['pca_components']}.png"
                label = f"Download {selected_method}"
            elif method_key == 'svd':
                download_img = images['svd']
                filename = f"svd_compressed_n{params['svd_components']}.png"
                label = f"Download {selected_method}"
            else:
                download_img = images['kmeans']
                filename = f"kmeans_compressed_k{params['kmeans_clusters']}.png"
                label = f"Download {selected_method}"
            
            # Center the download button
            col_dl_center, col_dl_center2, col_dl_center3 = st.columns([1, 2, 1])
            with col_dl_center2:
                if get_download_button(
                    download_img, 
                    filename,
                    f"⬇️ {label}",
                    key_prefix="dl_single"
                ):
                    st.success("✅ Download started!")

# ============ METRICS DI BAWAH COMPRESS (DI LUAR KOLOM) ============
if 'images' in st.session_state:
    images = st.session_state['images']
    params = st.session_state['params']
    
    # Pastikan metrics_data ada
    if not st.session_state.get('metrics_computed', False):
        with st.spinner("Calculating metrics..."):
            metrics_data = {}
            for name, img in images.items():
                if name != 'original':
                    metrics = compute_metrics(images['original'], img)
                    metrics_data[name] = metrics
            
            # Pastikan semua metode ada
            for method in ['pca', 'svd', 'kmeans']:
                if method not in metrics_data:
                    if method in images:
                        metrics = compute_metrics(images['original'], images[method])
                        metrics_data[method] = metrics
            
            st.session_state['metrics_data'] = metrics_data
            st.session_state['metrics_computed'] = True
    
    metrics_data = st.session_state['metrics_data']
    view_mode = st.session_state.get('radio_view_mode', 'Comparison')
    
    st.markdown("---")
    st.markdown("## 📈 Metrics")
    
    if view_mode == "Comparison":
        metric_names = ['MSE', 'PSNR', 'SSIM', 'Compression Ratio (%)', 'Original Size (KB)', 'Compressed Size (KB)']
        
        cols = st.columns([2, 1, 1, 1])
        cols[0].markdown("**Metric**")
        cols[1].markdown("**PCA**")
        cols[2].markdown("**SVD**")
        cols[3].markdown("**K-Means**")
        
        for metric in metric_names:
            cols = st.columns([2, 1, 1, 1])
            cols[0].markdown(f"**{metric}**")
            for i, method in enumerate(['pca', 'svd', 'kmeans']):
                if method in metrics_data:
                    val = metrics_data[method][metric]
                    if isinstance(val, float):
                        if metric in ['PSNR', 'SSIM']:
                            cols[i+1].markdown(f"{val:.4f}")
                        elif metric in ['Compression Ratio (%)']:
                            cols[i+1].markdown(f"{val:.2f}%")
                        elif 'Size' in metric:
                            cols[i+1].markdown(f"{val:.2f}")
                        else:
                            cols[i+1].markdown(f"{val:.6f}")
                    else:
                        cols[i+1].markdown(str(val))
                else:
                    cols[i+1].markdown("N/A")
        
        # Performance Comparison
        st.markdown("---")
        st.markdown("## 📊 Performance Comparison")
        
        methods = ['PCA', 'SVD', 'K-Means']
        method_keys = ['pca', 'svd', 'kmeans']
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Cek apakah semua metode ada di metrics_data
        available_methods = [m for m in method_keys if m in metrics_data]
        
        if len(available_methods) > 0:
            psnr_values = [metrics_data[m]['PSNR'] for m in available_methods]
            ssim_values = [metrics_data[m]['SSIM'] for m in available_methods]
            cr_values = [metrics_data[m]['Compression Ratio (%)'] for m in available_methods]
            method_labels = [{'pca':'PCA', 'svd':'SVD', 'kmeans':'K-Means'}[m] for m in available_methods]
            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1'][:len(available_methods)]
            
            axes[0, 0].bar(method_labels, psnr_values, color=colors)
            axes[0, 0].set_title('PSNR (Higher is Better)', fontsize=12)
            axes[0, 0].set_ylabel('PSNR (dB)')
            axes[0, 0].grid(True, alpha=0.3)
            
            axes[0, 1].bar(method_labels, ssim_values, color=colors)
            axes[0, 1].set_title('SSIM (Higher is Better)', fontsize=12)
            axes[0, 1].set_ylabel('SSIM')
            axes[0, 1].grid(True, alpha=0.3)
            
            axes[1, 0].bar(method_labels, cr_values, color=colors)
            axes[1, 0].set_title('Compression Ratio (Higher is Better)', fontsize=12)
            axes[1, 0].set_ylabel('Compression Ratio (%)')
            axes[1, 0].grid(True, alpha=0.3)
            
            x = np.arange(len(available_methods))
            width = 0.35
            
            orig_sizes = [metrics_data[m]['Original Size (KB)'] for m in available_methods]
            comp_sizes = [metrics_data[m]['Compressed Size (KB)'] for m in available_methods]
            
            axes[1, 1].bar(x - width/2, orig_sizes, width, label='Original', color='#95A5A6', alpha=0.7)
            axes[1, 1].bar(x + width/2, comp_sizes, width, label='Compressed', color='#3498DB', alpha=0.7)
            axes[1, 1].set_title('File Size Comparison', fontsize=12)
            axes[1, 1].set_ylabel('Size (KB)')
            axes[1, 1].set_xticks(x)
            axes[1, 1].set_xticklabels(method_labels)
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        st.pyplot(fig)
        
        st.info(f"**Processing Time**: {st.session_state.get('processing_time', 0):.2f} seconds")
    
    else:  # Single Method
        selected_method = st.session_state.get('select_single_method', 'PCA')
        method_key = METHOD_KEY_MAP.get(selected_method, selected_method.lower())
        
        # Tampilkan metrics untuk metode yang dipilih
        metric_names = ['MSE', 'PSNR', 'SSIM', 'Compression Ratio (%)', 'Original Size (KB)', 'Compressed Size (KB)']
        
        cols = st.columns([2, 1])
        cols[0].markdown("**Metric**")
        cols[1].markdown(f"**{selected_method}**")
        
        # Cek apakah method_key ada di metrics_data
        if method_key in metrics_data:
            for metric in metric_names:
                cols = st.columns([2, 1])
                cols[0].markdown(f"**{metric}**")
                val = metrics_data[method_key][metric]
                if isinstance(val, float):
                    if metric in ['PSNR', 'SSIM']:
                        cols[1].markdown(f"{val:.4f}")
                    elif metric in ['Compression Ratio (%)']:
                        cols[1].markdown(f"{val:.2f}%")
                    elif 'Size' in metric:
                        cols[1].markdown(f"{val:.2f}")
                    else:
                        cols[1].markdown(f"{val:.6f}")
                else:
                    cols[1].markdown(str(val))
        else:
            # Jika method tidak ditemukan, coba hitung ulang metrics
            st.warning(f"Metrics for {selected_method} not found. Recalculating...")
            with st.spinner("Recalculating metrics..."):
                metrics_data = {}
                for name, img in images.items():
                    if name != 'original':
                        metrics = compute_metrics(images['original'], img)
                        metrics_data[name] = metrics
                
                # Pastikan semua metode ada
                for method in ['pca', 'svd', 'kmeans']:
                    if method not in metrics_data:
                        if method in images:
                            metrics = compute_metrics(images['original'], images[method])
                            metrics_data[method] = metrics
                
                st.session_state['metrics_data'] = metrics_data
                st.session_state['metrics_computed'] = True
                st.rerun()
        
        # Method-Specific Analysis
        st.markdown("---")
        st.markdown("## 📉 Method-Specific Analysis")
        
        # Gunakan uploaded_file dari session state untuk analisis
        if uploaded_file is not None and method_key in metrics_data:
            # ========== GRAFIK METHOD-SPECIFIC ==========
            if method_key == 'pca':
                # Grafik Explained Variance untuk PCA
                st.markdown("### PCA: Explained Variance")
                
                max_comp = min(200, params.get('pca_components', 50) * 2)
                max_comp = min(max_comp, 200)
                
                with st.spinner("Calculating PCA explained variance..."):
                    explained_variance = get_pca_explained_variance(
                        uploaded_file,
                        params.get('grayscale', False),
                        max_comp,
                        params.get('enable_resize', True),
                        params.get('target_size', (256, 256))
                    )
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    n_components = range(1, len(explained_variance) + 1)
                    
                    ax.plot(n_components, explained_variance, 'b-', linewidth=2, marker='o', markersize=4)
                    ax.axhline(y=90, color='r', linestyle='--', linewidth=1.5, label='90% Variance')
                    ax.axhline(y=95, color='g', linestyle='--', linewidth=1.5, label='95% Variance')
                    
                    # Tandai posisi current components
                    current_n = params['pca_components']
                    if current_n <= len(explained_variance):
                        current_var = explained_variance[current_n - 1]
                        ax.axvline(x=current_n, color='orange', linestyle=':', linewidth=2, label=f'Current: n={current_n}')
                        ax.plot(current_n, current_var, 'ro', markersize=10)
                        ax.annotate(f'{current_var:.1f}%', 
                                   xy=(current_n, current_var),
                                   xytext=(current_n + 5, current_var - 5),
                                   fontsize=10, fontweight='bold')
                    
                    ax.set_xlabel('Number of Components', fontsize=12)
                    ax.set_ylabel('Explained Variance (%)', fontsize=12)
                    ax.set_title('PCA Explained Variance vs Number of Components', fontsize=14, fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    ax.legend()
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    
                    st.info(f"Current PCA Components: {current_n} | Explained Variance: {current_var:.2f}%")
                
                # Lanjutkan dengan grafik PSNR, SSIM, CR yang sudah ada
                st.markdown("### PCA: Quality Metrics")
                max_comp = min(200, params.get('pca_components', 50) * 2)
                max_comp = min(max_comp, 200)
                step = max(1, max_comp // 15)
                
                compressed_images = []
                n_values = []
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i, n in enumerate(range(1, max_comp + 1, step)):
                    status_text.text(f"Processing PCA with n={n}...")
                    comp_img, _ = compress_pca(
                        uploaded_file, 
                        params.get('grayscale', False), 
                        n, 
                        params.get('enable_resize', True), 
                        params.get('target_size', (256, 256))
                    )
                    compressed_images.append(comp_img)
                    n_values.append(n)
                    progress_bar.progress((i + 1) / len(range(1, max_comp + 1, step)))
                
                status_text.empty()
                progress_bar.empty()
                
                metrics_range = compute_metrics_for_range(images['original'], compressed_images, 'PCA')
                
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                
                axes[0].plot(n_values, [m['psnr'] for m in metrics_range], 'b-', linewidth=2, marker='o', markersize=4)
                axes[0].axhline(y=30, color='r', linestyle='--', linewidth=1, label='Good (30dB)')
                axes[0].set_xlabel('Principal Components (PC)')
                axes[0].set_ylabel('PSNR (dB)')
                axes[0].set_title('PSNR vs PC')
                axes[0].grid(True, alpha=0.3)
                axes[0].legend()
                
                current_n = params['pca_components']
                current_psnr = metrics_data['pca']['PSNR']
                axes[0].axvline(x=current_n, color='g', linestyle=':', linewidth=2, label=f'Current: n={current_n}')
                axes[0].plot(current_n, current_psnr, 'go', markersize=8)
                
                axes[1].plot(n_values, [m['ssim'] for m in metrics_range], 'g-', linewidth=2, marker='s', markersize=4)
                axes[1].axhline(y=0.9, color='r', linestyle='--', linewidth=1, label='Good (0.9)')
                axes[1].set_xlabel('Principal Components (PC)')
                axes[1].set_ylabel('SSIM')
                axes[1].set_title('SSIM vs PC')
                axes[1].grid(True, alpha=0.3)
                axes[1].legend()
                
                current_ssim = metrics_data['pca']['SSIM']
                axes[1].axvline(x=current_n, color='g', linestyle=':', linewidth=2)
                axes[1].plot(current_n, current_ssim, 'go', markersize=8)
                
                axes[2].plot(n_values, [m['cr'] for m in metrics_range], 'r-', linewidth=2, marker='^', markersize=4)
                axes[2].set_xlabel('Principal Components (PC)')
                axes[2].set_ylabel('Compression Ratio (%)')
                axes[2].set_title('Compression Ratio vs PC')
                axes[2].grid(True, alpha=0.3)
                
                current_cr = metrics_data['pca']['Compression Ratio (%)']
                axes[2].axvline(x=current_n, color='g', linestyle=':', linewidth=2)
                axes[2].plot(current_n, current_cr, 'go', markersize=8)
                
                plt.tight_layout()
                st.pyplot(fig)
                
                st.info(f"Current PCA Components: {current_n} | PSNR: {current_psnr:.2f} dB | SSIM: {current_ssim:.4f}")
            
            elif method_key == 'svd':
                # Grafik Energy Retained untuk SVD
                st.markdown("### SVD: Energy Retained")
                
                max_rank = min(200, params.get('svd_components', 50) * 2)
                max_rank = min(max_rank, 200)
                
                with st.spinner("Calculating SVD energy retained..."):
                    energy_retained = get_svd_energy_retained(
                        uploaded_file,
                        params.get('grayscale', False),
                        max_rank,
                        params.get('enable_resize', True),
                        params.get('target_size', (256, 256))
                    )
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ranks = range(1, len(energy_retained) + 1)
                    
                    ax.plot(ranks, energy_retained, 'b-', linewidth=2, marker='o', markersize=4)
                    ax.axhline(y=90, color='r', linestyle='--', linewidth=1.5, label='90% Energy')
                    ax.axhline(y=95, color='g', linestyle='--', linewidth=1.5, label='95% Energy')
                    
                    # Tandai posisi current rank
                    current_n = params['svd_components']
                    if current_n <= len(energy_retained):
                        current_energy = energy_retained[current_n - 1]
                        ax.axvline(x=current_n, color='orange', linestyle=':', linewidth=2, label=f'Current: rank={current_n}')
                        ax.plot(current_n, current_energy, 'ro', markersize=10)
                        ax.annotate(f'{current_energy:.1f}%', 
                                   xy=(current_n, current_energy),
                                   xytext=(current_n + 5, current_energy - 5),
                                   fontsize=10, fontweight='bold')
                    
                    ax.set_xlabel('Rank (k)', fontsize=12)
                    ax.set_ylabel('Energy Retained (%)', fontsize=12)
                    ax.set_title('SVD Energy Retained vs Rank', fontsize=14, fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    ax.legend()
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    
                    st.info(f"Current SVD Rank: {current_n} | Energy Retained: {current_energy:.2f}%")
                
                # Lanjutkan dengan grafik PSNR, SSIM, CR yang sudah ada
                st.markdown("### SVD: Quality Metrics")
                max_comp = min(200, params.get('svd_components', 50) * 2)
                max_comp = min(max_comp, 200)
                step = max(1, max_comp // 15)
                
                compressed_images = []
                n_values = []
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i, n in enumerate(range(1, max_comp + 1, step)):
                    status_text.text(f"Processing SVD with rank={n}...")
                    comp_img, _ = compress_svd(
                        uploaded_file, 
                        params.get('grayscale', False), 
                        n, 
                        params.get('enable_resize', True), 
                        params.get('target_size', (256, 256))
                    )
                    compressed_images.append(comp_img)
                    n_values.append(n)
                    progress_bar.progress((i + 1) / len(range(1, max_comp + 1, step)))
                
                status_text.empty()
                progress_bar.empty()
                
                metrics_range = compute_metrics_for_range(images['original'], compressed_images, 'SVD')
                
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                
                axes[0].plot(n_values, [m['psnr'] for m in metrics_range], 'b-', linewidth=2, marker='o', markersize=4)
                axes[0].axhline(y=30, color='r', linestyle='--', linewidth=1, label='Good (30dB)')
                axes[0].set_xlabel('Rank (Singular Values)')
                axes[0].set_ylabel('PSNR (dB)')
                axes[0].set_title('PSNR vs Rank')
                axes[0].grid(True, alpha=0.3)
                axes[0].legend()
                
                current_n = params['svd_components']
                current_psnr = metrics_data['svd']['PSNR']
                axes[0].axvline(x=current_n, color='g', linestyle=':', linewidth=2, label=f'Current: n={current_n}')
                axes[0].plot(current_n, current_psnr, 'go', markersize=8)
                
                axes[1].plot(n_values, [m['ssim'] for m in metrics_range], 'g-', linewidth=2, marker='s', markersize=4)
                axes[1].axhline(y=0.9, color='r', linestyle='--', linewidth=1, label='Good (0.9)')
                axes[1].set_xlabel('Rank (Singular Values)')
                axes[1].set_ylabel('SSIM')
                axes[1].set_title('SSIM vs Rank')
                axes[1].grid(True, alpha=0.3)
                axes[1].legend()
                
                current_ssim = metrics_data['svd']['SSIM']
                axes[1].axvline(x=current_n, color='g', linestyle=':', linewidth=2)
                axes[1].plot(current_n, current_ssim, 'go', markersize=8)
                
                axes[2].plot(n_values, [m['cr'] for m in metrics_range], 'r-', linewidth=2, marker='^', markersize=4)
                axes[2].set_xlabel('Rank (Singular Values)')
                axes[2].set_ylabel('Compression Ratio (%)')
                axes[2].set_title('Compression Ratio vs Rank')
                axes[2].grid(True, alpha=0.3)
                
                current_cr = metrics_data['svd']['Compression Ratio (%)']
                axes[2].axvline(x=current_n, color='g', linestyle=':', linewidth=2)
                axes[2].plot(current_n, current_cr, 'go', markersize=8)
                
                plt.tight_layout()
                st.pyplot(fig)
                
                st.info(f"Current SVD Rank: {current_n} | PSNR: {current_psnr:.2f} dB | SSIM: {current_ssim:.4f}")
            
            else:  # K-Means
                # Grafik WCSS untuk K-Means
                st.markdown("### K-Means: Within-Cluster Sum of Squares (WCSS)")
                
                max_clust = min(64, params.get('kmeans_clusters', 16) * 2)
                max_clust = min(max_clust, 64)
                
                with st.spinner("Calculating K-Means WCSS..."):
                    wcss_values = get_kmeans_wcss(
                        uploaded_file,
                        params.get('grayscale', False),
                        max_clust,
                        params.get('enable_resize', True),
                        params.get('target_size', (256, 256))
                    )
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    k_values = range(2, len(wcss_values) + 2)
                    
                    ax.plot(k_values, wcss_values, 'b-', linewidth=2, marker='o', markersize=4)
                    
                    # Tandai posisi current clusters
                    current_k = params['kmeans_clusters']
                    if current_k <= max_clust:
                        current_wcss = wcss_values[current_k - 2]
                        ax.axvline(x=current_k, color='orange', linestyle=':', linewidth=2, label=f'Current: K={current_k}')
                        ax.plot(current_k, current_wcss, 'ro', markersize=10)
                        ax.annotate(f'{current_wcss:.0f}', 
                                   xy=(current_k, current_wcss),
                                   xytext=(current_k + 2, current_wcss + max(wcss_values)*0.05),
                                   fontsize=10, fontweight='bold')
                    
                    ax.set_xlabel('Number of Clusters (K)', fontsize=12)
                    ax.set_ylabel('WCSS (Inertia)', fontsize=12)
                    ax.set_title('K-Means WCSS vs Number of Clusters', fontsize=14, fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    ax.legend()
                    
                    plt.tight_layout()
                    st.pyplot(fig)
                    
                    # Tambahkan informasi elbow
                    if len(wcss_values) > 2:
                        # Cari titik elbow (perubahan terbesar)
                        wcss_diff = np.diff(wcss_values)
                        elbow_k = np.argmax(-np.diff(wcss_diff)) + 2 if len(wcss_diff) > 1 else 2
                        st.info(f"Current K-Means Clusters: {current_k} | WCSS: {current_wcss:.2f} | Recommended K (elbow): {elbow_k}")
                
                # Lanjutkan dengan grafik PSNR, SSIM, CR yang sudah ada
                st.markdown("### K-Means: Quality Metrics")
                max_clust = min(64, params.get('kmeans_clusters', 16) * 2)
                max_clust = min(max_clust, 64)
                step = max(1, max_clust // 10)
                
                compressed_images = []
                k_values = []
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i, k in enumerate(range(2, max_clust + 1, step)):
                    status_text.text(f"Processing K-Means with k={k}...")
                    comp_img, _ = compress_kmeans(
                        uploaded_file, 
                        params.get('grayscale', False), 
                        k, 
                        params.get('enable_resize', True), 
                        params.get('target_size', (256, 256))
                    )
                    compressed_images.append(comp_img)
                    k_values.append(k)
                    progress_bar.progress((i + 1) / len(range(2, max_clust + 1, step)))
                
                status_text.empty()
                progress_bar.empty()
                
                metrics_range = compute_metrics_for_range(images['original'], compressed_images, 'K-Means')
                
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                
                axes[0].plot(k_values, [m['psnr'] for m in metrics_range], 'b-', linewidth=2, marker='o', markersize=4)
                axes[0].axhline(y=30, color='r', linestyle='--', linewidth=1, label='Good (30dB)')
                axes[0].set_xlabel('Clusters (K)')
                axes[0].set_ylabel('PSNR (dB)')
                axes[0].set_title('PSNR vs K')
                axes[0].grid(True, alpha=0.3)
                axes[0].legend()
                
                current_k = params['kmeans_clusters']
                current_psnr = metrics_data['kmeans']['PSNR']
                axes[0].axvline(x=current_k, color='g', linestyle=':', linewidth=2, label=f'Current: K={current_k}')
                axes[0].plot(current_k, current_psnr, 'go', markersize=8)
                
                axes[1].plot(k_values, [m['ssim'] for m in metrics_range], 'g-', linewidth=2, marker='s', markersize=4)
                axes[1].axhline(y=0.9, color='r', linestyle='--', linewidth=1, label='Good (0.9)')
                axes[1].set_xlabel('Clusters (K)')
                axes[1].set_ylabel('SSIM')
                axes[1].set_title('SSIM vs K')
                axes[1].grid(True, alpha=0.3)
                axes[1].legend()
                
                current_ssim = metrics_data['kmeans']['SSIM']
                axes[1].axvline(x=current_k, color='g', linestyle=':', linewidth=2)
                axes[1].plot(current_k, current_ssim, 'go', markersize=8)
                
                axes[2].plot(k_values, [m['cr'] for m in metrics_range], 'r-', linewidth=2, marker='^', markersize=4)
                axes[2].set_xlabel('Clusters (K)')
                axes[2].set_ylabel('Compression Ratio (%)')
                axes[2].set_title('Compression Ratio vs K')
                axes[2].grid(True, alpha=0.3)
                
                current_cr = metrics_data['kmeans']['Compression Ratio (%)']
                axes[2].axvline(x=current_k, color='g', linestyle=':', linewidth=2)
                axes[2].plot(current_k, current_cr, 'go', markersize=8)
                
                plt.tight_layout()
                st.pyplot(fig)
                
                st.info(f"Current K-Means Clusters: {current_k} | PSNR: {current_psnr:.2f} dB | SSIM: {current_ssim:.4f}")
        else:
            if method_key not in metrics_data:
                st.warning("Please compress the image first to see method-specific analysis.")

# ============ FOOTER ============
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    Made with ❤️ using Streamlit | Image Compression with PCA, SVD, and K-Means
</div>
""", unsafe_allow_html=True)