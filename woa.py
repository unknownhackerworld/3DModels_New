import numpy as np
import trimesh
import pywt
from PIL import Image
import math
import os
import random
from datetime import datetime

def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}")


# =========================================================
# 1. Mesh Loading & Normalization
# =========================================================


def load_and_normalize_mesh(path):
    mesh = trimesh.load(path, process=False)
    V = mesh.vertices.copy()

    # Translation invariance
    V -= V.mean(axis=0)

    # Scale invariance
    scale = np.linalg.norm(V)
    V /= scale

    mesh.vertices = V
    return mesh


# =========================================================
# 2. Watermark Processing (64x64 -> {-1,+1})
# =========================================================


def load_watermark(path, size=(64, 64)):
    img = Image.open(path).convert("L").resize(size)
    wm = np.array(img)
    wm = (wm > 128).astype(np.int8)
    wm[wm == 0] = -1
    return wm.flatten()


# =========================================================
# 3. DWT / IDWT on Vertex Coordinates
# =========================================================


def dwt_vertices(vertices, wavelet="haar"):
    coeffs = []
    for axis in range(3):
        cA, cD = pywt.dwt(vertices[:, axis], wavelet)
        coeffs.append([cA.copy(), cD.copy()])
    return coeffs


def idwt_vertices(coeffs, wavelet="haar"):
    rec = []
    for cA, cD in coeffs:
        rec.append(pywt.idwt(cA, cD, wavelet))
    return np.stack(rec, axis=1)


# =========================================================
# 4. Metrics: NCC, PSNR, Hausdorff Distance
# =========================================================


def compute_ncc(w1, w2):
    return np.sum(w1 * w2) / np.sqrt(np.sum(w1**2) * np.sum(w2**2))


def compute_psnr(original, modified):
    mse = np.mean((original - modified) ** 2)
    if mse == 0:
        return 100
    return 10 * math.log10(1.0 / mse)


def hausdorff_distance(A, B):
    from scipy.spatial import cKDTree

    tree_A = cKDTree(A)
    tree_B = cKDTree(B)

    d1, _ = tree_A.query(B)
    d2, _ = tree_B.query(A)

    return max(d1.max(), d2.max())


# =========================================================
# 5. Embed & Extract (Blind)
# =========================================================


def embed_with_alpha(mesh, watermark, alpha):
    vertices = mesh.vertices.copy()
    coeffs = dwt_vertices(vertices)

    cA, cD = coeffs[1]

    # -------- ADD HERE (capacity-aware length) --------
    max_capacity = int(1 * len(cD))  # use only 10% of coeffs
    L = min(len(watermark), max_capacity)
    # --------------------------------------------------

    cD[:L] += alpha * watermark[:L]
    coeffs[1] = [cA, cD]

    mesh.vertices = idwt_vertices(coeffs)[: len(vertices)]
    return mesh, L  # <-- return L


def extract_blind(mesh, L):
    coeffs = dwt_vertices(mesh.vertices)
    _, cD = coeffs[1]

    extracted = np.sign(cD[:L])
    extracted[extracted == 0] = 1
    return extracted

def get_unique_filename(base_path):
    """
    If base_path exists, append _001, _002, ...
    """
    if not os.path.exists(base_path):
        return base_path

    base, ext = os.path.splitext(base_path)
    idx = 1
    while True:
        new_path = f"{base}_{idx:03d}{ext}"
        if not os.path.exists(new_path):
            return new_path
        idx += 1


# =========================================================
# 6. Whale Optimization Algorithm (TRUE WOA)
# =========================================================


class Whale:
    def __init__(self, alpha_min, alpha_max):
        self.alpha = random.uniform(alpha_min, alpha_max)
        self.fitness = float("inf")


def woa_optimize_alpha(
    mesh, watermark, alpha_min=1e-6, alpha_max=1e-3, population_size=15, iterations=30
):
    whales = [Whale(alpha_min, alpha_max) for _ in range(population_size)]
    best_whale = whales[0]

    original_vertices = mesh.vertices.copy()

    for t in range(iterations):
        a = 2 - 2 * (t / iterations)  # linearly decreases from 2 to 0

        for whale in whales:
            test_mesh, L = embed_with_alpha(mesh.copy(), watermark, whale.alpha)
            extracted = extract_blind(test_mesh, L)
            ncc = compute_ncc(watermark[:L], extracted)

            psnr = compute_psnr(original_vertices, test_mesh.vertices)
            hd = hausdorff_distance(original_vertices, test_mesh.vertices)

            # Fitness (minimize)
            whale.fitness = (1 - ncc) * 0.6 + (1 / psnr) * 0.2 + hd * 0.2

            if whale.fitness < best_whale.fitness:
                best_whale = whale

        # Update whales
        for whale in whales:
            r1 = random.random()
            r2 = random.random()
            A = 2 * a * r1 - a
            C = 2 * r2
            p = random.random()

            if p < 0.5:
                if abs(A) < 1:
                    # Encircling best whale
                    D = abs(C * best_whale.alpha - whale.alpha)
                    whale.alpha = best_whale.alpha - A * D
                else:
                    # Search randomly
                    rand_whale = random.choice(whales)
                    D = abs(C * rand_whale.alpha - whale.alpha)
                    whale.alpha = rand_whale.alpha - A * D
            else:
                # Spiral update
                D = abs(best_whale.alpha - whale.alpha)
                l = random.uniform(-1, 1)
                whale.alpha = (
                    D * math.exp(0.5 * l) * math.cos(2 * math.pi * l) + best_whale.alpha
                )

            # Clamp alpha
            whale.alpha = np.clip(whale.alpha, alpha_min, alpha_max)

        log(f"[WOA] Iter {t+1}/{iterations} | Best α = {best_whale.alpha:.2e}")


    return best_whale.alpha


def print_mesh_info(mesh, mesh_path=None):
    V = mesh.vertices
    F = mesh.faces if mesh.faces is not None else []

    bbox = mesh.bounding_box.extents
    bbox_diag = np.linalg.norm(bbox)

    log("========== 3D MODEL INFO ==========")
    log(f"Vertices          : {len(V)}")
    log(f"Faces             : {len(F)}")
    log(f"Bounding box      : {bbox}")
    log(f"Bounding box diag : {bbox_diag:.4f}")
    log("==================================")


    if mesh_path:
        try:
            size_mb = os.path.getsize(mesh_path) / (1024 * 1024)
            print(f"File size         : {size_mb:.2f} MB")
        except:
            pass

    print("==================================\n")


# =========================================================
# 7. MAIN PIPELINE
# =========================================================

if __name__ == "__main__":

    mesh_path = "models/stanford-bunny.obj"
    watermark_path = "watermark.png"

    mesh = load_and_normalize_mesh(mesh_path)
    watermark = load_watermark(watermark_path)

    # ---- PRINT MODEL INFO ----
    print_mesh_info(mesh, mesh_path)

    log("[+] Running TRUE WOA to optimize alpha...")
   # optimal_alpha = woa_optimize_alpha(mesh, watermark)

   # print(f"\n[✔] Optimal Alpha Found: {optimal_alpha:.2e}")

    # ---- FINAL EMBEDDING ----
    watermarked_mesh, L = embed_with_alpha(mesh.copy(), watermark, 5.73e-04)
    orig_name = os.path.splitext(os.path.basename(mesh_path))[0]

    wm_obj_path = get_unique_filename(
        os.path.join("watermark", f"{orig_name}.obj")
    )

    watermarked_mesh.export(wm_obj_path)
    log(f"[✔] Watermarked mesh saved as {wm_obj_path}")


    # ---- BLIND EXTRACTION ----
    extracted = extract_blind(watermarked_mesh, L)

    ncc = compute_ncc(watermark[:L], extracted)
    psnr = compute_psnr(mesh.vertices, watermarked_mesh.vertices)
    hd = hausdorff_distance(mesh.vertices, watermarked_mesh.vertices)

    print("\n========== WATERMARK METRICS ==========")
    print(f"Effective payload (L) : {L}")
    print(f"NCC                  : {ncc:.4f}")
    print(f"PSNR                 : {psnr:.2f} dB")
    print(f"Hausdorff Distance   : {hd:.6f}")
    print("======================================\n")

    # ---- SAVE EXTRACTED WATERMARK ----
    img = extracted.reshape(int(np.sqrt(L)), int(np.sqrt(L)))
    img = ((img + 1) / 2 * 255).astype(np.uint8)
    wm_img_path = get_unique_filename(
    os.path.join("extraction", f"{orig_name}.png")
)

    Image.fromarray(img).save(wm_img_path)
    log(f"[✔] Extracted watermark saved as {wm_img_path}")


    print("[✔] Watermark extracted blindly and saved.")

