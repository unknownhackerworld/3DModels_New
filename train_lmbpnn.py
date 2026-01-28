import numpy as np
import trimesh
import pywt
from PIL import Image
import math
import random
import os
import logging
from numpy.linalg import inv
from scipy.spatial import cKDTree
import csv
# ==================================================
# LOGGING SETUP
# ==================================================

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("logs/train_lmbpnn_3.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

LOGGER = logging.getLogger()

CSV_PATH = "alpha_training_data.csv"

def init_csv():
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["model"] + [f"f{i}" for i in range(6)] + ["alpha"]
            )
        LOGGER.info("CSV initialized")

def append_csv(model_name, features, alpha):
    with open(CSV_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([model_name] + features.tolist() + [alpha])


# ==================================================
# Mesh Loading & Normalization (GEOMETRY ONLY)
# ==================================================

def load_and_normalize_mesh(path):
    LOGGER.info(f"Loading mesh: {path}")
    mesh = trimesh.load(path, process=False, force="mesh")

    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))

    V = mesh.vertices.copy()
    V -= V.mean(axis=0)
    V /= np.linalg.norm(V)  # geometric scale invariance ONLY

    mesh.vertices = V
    return mesh

# ==================================================
# Watermark
# ==================================================

def load_watermark(path, size=(16, 16)):
    img = Image.open(path).convert("L").resize(size)
    wm = (np.array(img) > 128).astype(np.int8)
    wm[wm == 0] = -1
    return wm.flatten()

# ==================================================
# DWT
# ==================================================

def dwt_vertices(vertices):
    coeffs = []
    for i in range(3):
        cA, cD = pywt.dwt(vertices[:, i], "haar")
        coeffs.append([cA.copy(), cD.copy()])
    return coeffs

def idwt_vertices(coeffs):
    return np.stack([pywt.idwt(cA, cD, "haar") for cA, cD in coeffs], axis=1)

# ==================================================
# Metrics
# ==================================================

def compute_ncc(w1, w2):
    L = min(len(w1), len(w2))
    return np.sum(w1[:L] * w2[:L]) / np.sqrt(np.sum(w1[:L]**2) * np.sum(w2[:L]**2))

def compute_psnr(A, B):
    mse = np.mean((A - B) ** 2)
    return 100 if mse == 0 else 10 * math.log10(1.0 / mse)

def hausdorff_distance(A, B):
    tA, tB = cKDTree(A), cKDTree(B)
    return max(tA.query(B)[0].max(), tB.query(A)[0].max())

# ==================================================
# Embed / Extract
# ==================================================

def embed_with_alpha(mesh, watermark, alpha):
    coeffs = dwt_vertices(mesh.vertices)
    cA, cD = coeffs[1]
    L = min(len(watermark), len(cD))
    cD[:L] += alpha * watermark[:L]
    coeffs[1] = [cA, cD]
    mesh.vertices = idwt_vertices(coeffs)[:len(mesh.vertices)]
    return mesh

def extract_blind(mesh, L):
    coeffs = dwt_vertices(mesh.vertices)
    _, cD = coeffs[1]
    out = np.sign(cD[:L])
    out[out == 0] = 1
    return out

# ==================================================
# TRUE WOA
# ==================================================

class Whale:
    def __init__(self):
        self.alpha = random.uniform(1e-6, 1e-3)
        self.fitness = float("inf")

def woa_optimize_alpha(mesh, watermark, iters=30, pop=15):
    whales = [Whale() for _ in range(pop)]
    best = whales[0]
    original = mesh.vertices.copy()

    for t in range(iters):
        a = 2 - 2 * (t / iters)

        for w in whales:
            test = embed_with_alpha(mesh.copy(), watermark, w.alpha)
            ext = extract_blind(test, len(watermark))

            w.fitness = (
                (1 - compute_ncc(watermark, ext)) * 0.6 +
                (1 / compute_psnr(original, test.vertices)) * 0.2 +
                hausdorff_distance(original, test.vertices) * 0.2
            )

            if w.fitness < best.fitness:
                best = w

        for w in whales:
            r1, r2, p = random.random(), random.random(), random.random()
            A = 2 * a * r1 - a
            C = 2 * r2

            if p < 0.5:
                D = abs(C * best.alpha - w.alpha)
                w.alpha = best.alpha - A * D
            else:
                D = abs(best.alpha - w.alpha)
                l = random.uniform(-1, 1)
                w.alpha = D * math.exp(0.5 * l) * math.cos(2 * math.pi * l) + best.alpha

            w.alpha = np.clip(w.alpha, 1e-6, 1e-3)

        LOGGER.info(f"[WOA] Iter {t+1}/{iters} | Best alpha = {best.alpha:.2e}")

    return best.alpha

# ==================================================
# Feature Extraction
# ==================================================

def extract_features(mesh):
    V = mesh.vertices
    edges = mesh.edges_unique_length
    bbox = mesh.bounding_box.extents
    return np.array([
        len(V),
        mesh.area,
        mesh.volume if mesh.is_watertight else 0.0,
        edges.mean(),
        edges.std(),
        bbox.max() / (bbox.min() + 1e-8)
    ], dtype=np.float64)

# ==================================================
# Feature Normalization (CRITICAL)
# ==================================================

def normalize_features(X, save=True):
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    Xn = (X - mean) / std
    if save:
        np.savez("feature_norm.npz", mean=mean, std=std)
        LOGGER.info("Feature normalization stats saved")
    return Xn

# ==================================================
# Dataset Builder
# ==================================================

def build_dataset(models_dir, watermark):
    init_csv()

    X, y = [], []

    processed = set()
    if os.path.exists(CSV_PATH):
        with open(CSV_PATH, "r") as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                processed.add(row[0])
                X.append([float(v) for v in row[1:7]])
                y.append(float(row[7]))

    LOGGER.info(f"Resuming from {len(processed)} models")

    for f in os.listdir(models_dir):
        if not f.endswith(".obj") or f in processed:
            continue

        LOGGER.info(f"[DATA] Processing {f}")
        mesh = load_and_normalize_mesh(os.path.join(models_dir, f))

        alpha = woa_optimize_alpha(mesh, watermark)
        features = extract_features(mesh)

        append_csv(f, features, alpha)

        X.append(features)
        y.append(alpha)

        LOGGER.info(f"Saved → {f} | alpha={alpha:.2e}")

    return np.array(X), np.array(y).reshape(-1, 1)


# ==================================================
# LMBPNN (LM on Output Layer)
# ==================================================

class LMBPNN:
    def __init__(self, input_dim, hidden_dim=10):
        self.W1 = np.random.randn(input_dim, hidden_dim) * 0.1
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = np.random.randn(hidden_dim, 1) * 0.1
        self.b2 = np.zeros((1, 1))
        self.mu = 0.01

    def forward(self, X):
        self.A1 = np.tanh(X @ self.W1 + self.b1)
        return self.A1 @ self.W2 + self.b2

    def train(self, X, y, epochs=50):
        for e in range(epochs):
            y_pred = self.forward(X)
            err = y - y_pred
            J = np.hstack([self.A1, np.ones((len(X), 1))])
            H = J.T @ J + self.mu * np.eye(J.shape[1])
            delta = inv(H) @ J.T @ err
            self.W2 += delta[:-1].reshape(self.W2.shape)
            self.b2 += delta[-1].reshape(self.b2.shape)
            LOGGER.info(f"[LMBPNN] Epoch {e+1} | MSE={np.mean(err**2):.3e}")

    def save(self, path):
        np.savez(path, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)

# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":
    watermark = load_watermark("watermark.png")
    X, y = build_dataset("models", watermark)

    X = normalize_features(X)

    model = LMBPNN(input_dim=X.shape[1])
    model.train(X, y)
    model.save("lmbpnn_model.npz")

    LOGGER.info("Training completed successfully")
