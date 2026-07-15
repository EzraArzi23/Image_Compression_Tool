import io
import base64
import numpy as np
import streamlit as st

from PIL import Image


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