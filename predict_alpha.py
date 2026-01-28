import numpy as np
import trimesh
from train_lmbpnn import extract_features, LMBPNN, load_and_normalize_mesh

def predict_alpha(model_path, mesh_path):
    mesh = load_and_normalize_mesh(mesh_path)

    features = extract_features(mesh).reshape(1, -1)

    # load normalization stats
    norm = np.load("feature_norm.npz")
    features = (features - norm["mean"]) / norm["std"]

    model = LMBPNN(input_dim=features.shape[1])
    data = np.load(model_path)
    model.W1, model.b1 = data["W1"], data["b1"]
    model.W2, model.b2 = data["W2"], data["b2"]

    alpha = model.forward(features)[0, 0]

    # PHYSICAL CONSTRAINTS
    alpha = abs(alpha)
    alpha = np.clip(alpha, 1e-6, 1e-3)

    return alpha

if __name__ == "__main__":
    alpha = predict_alpha("lmbpnn_model.npz", "models/stanford-bunny.obj")
    print(f"[PREDICTED] Alpha = {alpha:.2e}")
