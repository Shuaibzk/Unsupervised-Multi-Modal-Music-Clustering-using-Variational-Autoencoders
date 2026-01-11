# Unsupervised Multi-Modal Music Clustering using Variational Autoencoders

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)](https://pytorch.org/)

## 📋 Overview

This project explores unsupervised learning approaches using Variational Autoencoders (VAEs) for hybrid-language and multi-genre music clustering. The work is organized into three difficulty levels:

1. **Easy Task:** Basic VAE for English–Bangla song clustering using pre-extracted audio features.
2. **Medium Task:** Multi-modal convolutional VAE combining audio spectrograms and text embeddings (Sentence-BERT) for genre clustering on the FMA-Small dataset.
3. **Hard Task:** Conditional VAE (CVAE) with genre label conditioning, compared against simpler baselines including PCA and vanilla autoencoders.

The implementation was developed primarily in a single Kaggle notebook, which contains all three tasks end-to-end.

---

## 🧠 Key Findings

- **Simpler models can outperform complex generative models** for unsupervised clustering.
  - Vanilla Autoencoder + K-Means achieved the best label-based metrics (ARI, NMI, Purity) on FMA-Small.
  - PCA often provided stronger internal cluster separation than VAEs.
- **Reconstruction quality does not directly imply good clustering.** CVAE achieved strong reconstructions but weak clustering performance.
- **Multi-modal fusion (audio + text) helps modestly**, improving ARI/NMI by a few percentage points compared to audio-only features.
- **Music genre clustering is inherently ambiguous**, leading to low absolute ARI/NMI values across all methods.

---

## 📁 Project Structure

```text
vae-music-clustering/
├── data/
│   └── readme.md              
│
├── notebooks/
│   ├── vae_music_clustering_all_tasks.ipynb
│   └── README.md              
│
├── src/
│   ├── easy_task
│   ├── medium_task
│   └── hard_task              
│
├── results/
│   ├── latent_visualization/   # t-SNE plots, reconstructions, metric plots
│   ├── model_checkpoints/      # Trained model weights (.pth) – ignored by Git
│   └── clustering_metrics.csv  # Aggregated clustering metrics (if exported)
│
├── report.pdf                  # NeurIPS-style project report
├── .gitignore                  # Ignore large data, models, caches
└── README.md                   # (this file)
```

> **Note:** Large datasets (FMA-Small, Spotify Songs, Bangla Music) and raw audio files are **not** stored in this repository. See `data/README.md` for download instructions.

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/vae-music-clustering.git
cd vae-music-clustering
```

### 2. Create and Activate a Virtual Environment (Recommended)

On **Windows (PowerShell or Command Prompt)**:

```bash
python -m venv venv
venv\Scripts\activate
```

On **Linux/macOS**:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download Datasets

Follow the instructions in `data/README.md`. In summary:

- **Easy Task (Hybrid English–Bangla):**
  - Kaggle: *Audio Features and Lyrics of Spotify Songs* (English)
  - Kaggle: *Bangla Music Dataset* (Bangla)
- **Medium & Hard Tasks (FMA-Small):**
  - Kaggle: *FMA Free Music Archive Small/Medium* (use the Small split)

After downloading, organize them as:

```text
data/
├── audio/
│   ├── spotify_songs/   # Spotify dataset files
│   ├── bangla_songs/    # Bangla music dataset files
│   └── fma_small/       # FMA-Small 30s clips
└── lyrics/
    └── ...              # Optional lyrics/text files
```

> If you run the project directly on Kaggle, datasets are attached there and local downloads are not necessary.

### 5. Run the Main Notebook

Start Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
notebooks/vae_music_clustering_all_tasks.ipynb
```

The notebook is organized into sections:

1. **Setup & Imports**
2. **Easy Task – English–Bangla Clustering**
3. **Medium Task – Multi-Modal VAE (FMA-Small)**
4. **Hard Task – Conditional VAE + Baselines**
5. **Results & Visualizations**

Run the cells in order from top to bottom. Training times (approximate):

- Easy Task: ~20 minutes
- Medium Task: ~40 minutes
- Hard Task: ~50 minutes

Use a GPU if possible (e.g., Kaggle, Colab, or local CUDA setup) for reasonable training time.

---

## 🧱 Methods Summary

### Easy Task: Basic VAE (Hybrid English–Bangla)

- **Input:** Pre-extracted audio features (MFCCs, spectral, temporal) from Spotify & Bangla music datasets.
- **Model:** Fully connected VAE with latent dimension 10.
- **Clustering:** K-Means on latent codes (best with \(k = 2\)).
- **Goal:** Separate English vs. Bangla songs.

### Medium Task: Multi-Modal Convolutional VAE (FMA-Small)

- **Inputs:**
  - Mel-spectrograms (128 \(\times\) 128) from 30s audio clips.
  - Sentence-BERT (MiniLM) embeddings (384D) of genre descriptions.
- **Model:** CNN encoder for audio + FC encoder for text, fused into a 32D latent space.
- **Clustering:** K-Means, Agglomerative, DBSCAN.
- **Goal:** Cluster 8 genres in FMA-Small using both audio and text.

### Hard Task: Conditional VAE (CVAE)

- **Conditioning:** Genre labels embedded into a 64D vector.
- **Latent Space:** 48D, combined with genre embedding in encoder/decoder.
- **Baselines:**
  - PCA + K-Means
  - Vanilla Autoencoder + K-Means
  - Direct Spectral Clustering
- **Goal:** Test whether conditioning improves clustering vs. simpler baselines.

---

## 📊 Evaluation Metrics

Clustering quality is evaluated using six metrics:

- **Silhouette Score** – Cohesion vs. separation (higher is better).
- **Calinski–Harabasz Index** – Between/within cluster variance (higher is better).
- **Davies–Bouldin Index** – Average cluster similarity (lower is better).
- **Adjusted Rand Index (ARI)** – Agreement with true labels (higher is better).
- **Normalized Mutual Information (NMI)** – Information overlap with labels (higher is better).
- **Cluster Purity** – Dominant class fraction per cluster (higher is better).

Results for Medium/Hard tasks are saved in `results/clustering_metrics.csv` and visualized in the notebook and report.

---

## 📚 Dependencies

Key packages listed in `requirements.txt`:

- `python >= 3.8`
- `torch >= 2.0.0`
- `torchvision >= 0.15.0`
- `torchaudio >= 2.0.0`
- `numpy >= 1.24.0`
- `pandas >= 2.0.0`
- `scikit-learn >= 1.3.0`
- `librosa >= 0.10.0`
- `sentence-transformers >= 2.2.0`
- `matplotlib >= 3.7.0`, `seaborn >= 0.12.0`
- `jupyter`, `ipykernel`, `tqdm`

Install all with:

```bash
pip install -r requirements.txt
```

---

## 📄 Report

A detailed NeurIPS-style report summarizing the methodology, experiments, and findings is provided as:

```text
report.pdf
```

This PDF includes:

- Abstract and introduction
- Related work
- Detailed method descriptions
- Experimental setup
- Quantitative and qualitative results
- Discussion, limitations, and future work

---

## 🔧 Future Improvements

Possible extensions and refactoring steps:

- Extract reusable code from the notebook into Python modules under `src/`:
  - `models.py`, `dataset.py`, `train.py`, `evaluate.py`, `utils.py`.
- Add configuration files (YAML/JSON) for experiment management.
- Add command-line interfaces (CLIs) for training and evaluation.
- Integrate WandB or TensorBoard for experiment tracking.
- Extend to larger datasets (FMA-Medium/Full, Million Song Dataset).

---

## 📝 Citation

If you use this project or ideas from it, please cite the accompanying report:

```bibtex
@article{zulkarnain2026vae,
  title   = {Unsupervised Multi-Modal Music Clustering using Variational Autoencoders},
  author  = {Zulkarnain, Shuaib},
  year    = {2026},
  journal = {Course Project Report},
  institution = {Brac University}
}
```

---

## 📧 Contact

**Shuaib Zulkarnain**    
Department of Computer Science and Engineering  
Brac University, Dhaka, Bangladesh  
Email: `shuaib.zulkarnain@g.bracu.ac.bd`

---

⭐ If you find this project useful, consider starring the repository on GitHub!