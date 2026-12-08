from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import additive_chi2_kernel, euclidean_distances
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ---------------------------------------------------------
# Configuration (hyperparameters selected on the eval sets)
# ---------------------------------------------------------

RANDOM_STATE = 3105
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_SIZE = 128

# Hand-crafted features.
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (3, 3)
LBP_POINTS = 8
LBP_RADIUS = 1
LBP_BINS = LBP_POINTS + 2   # number of "uniform" LBP codes
COLOR_BINS = 16
GRID_SIZE = 2               # color and LBP histograms per 2x2 cell

# Dense SIFT and Fisher vector.
SIFT_STEP = 8               # grid spacing in pixels
SIFT_SIZE = 16              # keypoint size in pixels
PCA_DIM = 64
GMM_COMPONENTS = 32

# Classifier.
SVM_C = 10.0
KERNEL_WEIGHTS = {"hog": 1.0, "color": 0.5, "lbp": 0.5, "sift": 2.0}
USE_FLIP = True             # add mirrored copies of ID training images

# Domain handling.
DOMAIN_SUPPRESSION = 4.0    # 0 disables feature down-weighting
USE_GATE = True
MAX_ID_FALSE_GATE_RATE = 0.10   # target ID rejection rate of the gate


# ---------------------------------------------------------
# Data loading
# ---------------------------------------------------------

def get_image_paths(folder):
    """Recursively collect image paths in a deterministic order."""
    return sorted(
        path for path in Path(folder).rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def load_labeled_id_dataset(root):
    """Load paths and labels from a folder with one subfolder per class.

    Class indices follow the alphabetical order of the subfolder names.
    """
    root = Path(root)
    classes = sorted(f.name for f in root.iterdir() if f.is_dir())
    if len(classes) < 2:
        raise ValueError("Expected at least two class folders.")

    class_to_idx = {name: index for index, name in enumerate(classes)}
    paths, labels = [], []
    for name in classes:
        class_paths = get_image_paths(root / name)
        paths.extend(class_paths)
        labels.extend([class_to_idx[name]] * len(class_paths))

    if not paths:
        raise ValueError("No images found.")
    return paths, np.asarray(labels, dtype=np.int64), class_to_idx


def load_rgb_image(path):
    """Load an image upright, in RGB, at a fixed size."""
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.uint8)


# ---------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------

def normalize_group(features):
    """Scale a vector to unit L2 length (zero vectors are unchanged)."""
    norm = np.linalg.norm(features)
    return features / norm if norm > 1e-8 else features


def extract_hog(rgb):
    """Histograms of oriented gradients: object shape and edges."""
    return hog(
        rgb2gray(rgb),
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        transform_sqrt=True,    # reduces lighting effects
    ).astype(np.float32)


def grid_histograms(channels, bins, value_range):
    """Normalized histogram of every channel in every grid cell.

    Using a grid keeps coarse information about where values occur.
    """
    height, width = channels[0].shape
    h, w = height // GRID_SIZE, width // GRID_SIZE
    features = []
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            for channel in channels:
                cell = channel[row * h:(row + 1) * h, col * w:(col + 1) * w]
                hist, _ = np.histogram(cell, bins=bins, range=value_range)
                hist = hist.astype(np.float32)
                features.extend(hist / (hist.sum() + 1e-8))
    return np.asarray(features, dtype=np.float32)


def extract_color_features(rgb):
    """Spatial hue, saturation and value histograms."""
    hsv = rgb2hsv(rgb)
    return grid_histograms(
        [hsv[:, :, i] for i in range(3)], COLOR_BINS, (0.0, 1.0)
    )


def extract_lbp(rgb):
    """Spatial Local Binary Pattern histograms: local texture."""
    gray = (rgb2gray(rgb) * 255).astype(np.uint8)
    codes = local_binary_pattern(gray, LBP_POINTS, LBP_RADIUS, "uniform")
    return grid_histograms([codes], LBP_BINS, (0, LBP_BINS))


def extract_dense_sift(rgb):
    """RootSIFT descriptors on a fixed grid, in row-major order."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    positions = range(SIFT_STEP, IMAGE_SIZE - SIFT_STEP + 1, SIFT_STEP)
    keypoints = [
        cv2.KeyPoint(float(x), float(y), float(SIFT_SIZE), 0.0)
        for y in positions for x in positions
    ]
    _, descriptors = cv2.SIFT_create().compute(gray, keypoints)
    # RootSIFT: L1 normalization followed by a square root.
    descriptors /= descriptors.sum(axis=1, keepdims=True) + 1e-8
    return np.sqrt(descriptors).astype(np.float32)


def extract_features(path, flip=False):
    """Return one row: HOG, color, LBP, then raw SIFT descriptors."""
    rgb = load_rgb_image(path)
    if flip:
        rgb = np.ascontiguousarray(rgb[:, ::-1])
    return np.concatenate([
        normalize_group(extract_hog(rgb)),
        normalize_group(extract_color_features(rgb)),
        normalize_group(extract_lbp(rgb)),
        extract_dense_sift(rgb).ravel(),
    ]).astype(np.float32)


def extract_dataset_features(paths, flip=False):
    """Stack the feature rows of several images."""
    return np.stack([extract_features(path, flip) for path in paths])


def split_features(X):
    """Split feature rows back into their four blocks."""
    blocks_per_side = (
        IMAGE_SIZE // HOG_PIXELS_PER_CELL[0] - HOG_CELLS_PER_BLOCK[0] + 1
    )
    n_hog = (
        blocks_per_side ** 2 * HOG_CELLS_PER_BLOCK[0] ** 2 * HOG_ORIENTATIONS
    )
    n_color = GRID_SIZE ** 2 * 3 * COLOR_BINS
    n_lbp = GRID_SIZE ** 2 * LBP_BINS
    ends = np.cumsum([n_hog, n_color, n_lbp])
    hog_x, color_x, lbp_x, sift_x = np.split(X, ends, axis=1)
    return {
        "hog": hog_x,
        "color": color_x,
        "lbp": lbp_x,
        "sift": sift_x.reshape(len(X), -1, 128),
    }


def fisher_vector(descriptors, positions, gmm):
    """Encode descriptors by how they deviate from the GMM.

    Computed for the whole image and each quadrant (spatial pyramid),
    using first- and second-order differences to each Gaussian.
    """
    posteriors = gmm.predict_proba(descriptors)
    diff = (descriptors[:, None, :] - gmm.means_) / np.sqrt(gmm.covariances_)
    first = posteriors[:, :, None] * diff
    second = posteriors[:, :, None] * (diff ** 2 - 1)

    row, col = positions
    regions = [np.ones(len(descriptors), dtype=bool)]
    regions += [(row == r) & (col == c) for r in (0, 1) for c in (0, 1)]

    parts = []
    for mask in regions:
        scale = mask.sum() * np.sqrt(gmm.weights_)[:, None]
        part = np.concatenate([
            (first[mask].sum(axis=0) / scale).ravel(),
            (second[mask].sum(axis=0) / (scale * np.sqrt(2))).ravel(),
        ])
        # Power and L2 normalization damp repeated ("bursty") patterns.
        parts.append(normalize_group(np.sign(part) * np.sqrt(np.abs(part))))
    return normalize_group(np.concatenate(parts)).astype(np.float32)


# ---------------------------------------------------------
# Model
# ---------------------------------------------------------

class HOGClassifier:
    """Multi-kernel SVM with an optional out-of-domain gate."""

    def __init__(self):
        self.class_to_idx = None
        self.classes_ = None

    def fit(self, X_id, y_id, X_ood, class_to_idx, X_flip=None):
        """Train from labeled ID rows and unlabeled OOD rows."""
        self.class_to_idx = class_to_idx
        self.classes_ = np.arange(len(class_to_idx))

        self._fit_suppression(X_id, X_ood)
        self._fit_encoder(X_id)

        # A mirrored copy shares its original's group, so the pair is
        # never split between training and validation folds.
        X_train, y_train = X_id, y_id
        groups = np.arange(len(X_id))
        if X_flip is not None:
            X_train = np.concatenate([X_id, X_flip])
            y_train = np.concatenate([y_id, y_id])
            groups = np.concatenate([groups, groups])

        self.train_blocks = self._encode(X_train)
        # The gate uses the original (unmirrored) ID images only.
        self._fit_gate(self.train_blocks["sift"][:len(X_id)],
                       self._encode(X_ood)["sift"])

        # Kernel bandwidth: the mean distance between training images.
        self.bandwidths = {
            name: self._distances(name, block, block).mean() + 1e-8
            for name, block in self.train_blocks.items() if name != "sift"
        }
        self._fit_svm(self._kernel(self.train_blocks), y_train, groups)
        return self

    def _hand(self, X):
        """Concatenate the hand-crafted (non-SIFT) blocks."""
        blocks = split_features(X)
        return np.concatenate(
            [blocks["hog"], blocks["color"], blocks["lbp"]], axis=1
        )

    def _fit_suppression(self, X_id, X_ood):
        """Give smaller weights to features that reveal the domain."""
        X = np.concatenate([self._hand(X_id), self._hand(X_ood)])
        domain = np.r_[np.zeros(len(X_id)), np.ones(len(X_ood))]
        model = LogisticRegression(
            C=0.1, max_iter=1000, class_weight="balanced"
        )
        model.fit(StandardScaler().fit_transform(X), domain)

        # A large coefficient means the feature differs between domains.
        importance = np.abs(model.coef_[0])
        importance = importance / (importance.mean() + 1e-8)
        weights = 1.0 / (1.0 + DOMAIN_SUPPRESSION * importance)
        self.feature_weights = weights / (weights.mean() + 1e-8)

    def _fit_encoder(self, X_id):
        """Fit PCA and the GMM on a sample of ID training descriptors."""
        if not KERNEL_WEIGHTS["sift"]:
            return
        descriptors = split_features(X_id)["sift"].reshape(-1, 128)
        rng = np.random.default_rng(RANDOM_STATE)
        sample = descriptors[rng.choice(
            len(descriptors), min(50000, len(descriptors)), replace=False
        )]
        self.pca = PCA(PCA_DIM, random_state=RANDOM_STATE).fit(sample)
        self.gmm = GaussianMixture(
            GMM_COMPONENTS, covariance_type="diag", reg_covar=1e-4,
            max_iter=50, random_state=RANDOM_STATE,
        ).fit(self.pca.transform(sample))

    def _encode(self, X):
        """Turn raw feature rows into the blocks used by the kernels."""
        blocks = split_features(X)
        n_hog = blocks["hog"].shape[1]
        n_color = blocks["color"].shape[1]
        weights = {
            "hog": self.feature_weights[:n_hog],
            "color": self.feature_weights[n_hog:n_hog + n_color],
            "lbp": self.feature_weights[n_hog + n_color:],
        }
        encoded = {
            name: blocks[name] * weights[name]
            for name in weights if KERNEL_WEIGHTS[name]
        }

        if KERNEL_WEIGHTS["sift"]:
            # Record which image half (row, column) each grid point is in.
            per_side = int(round(np.sqrt(blocks["sift"].shape[1])))
            half = (np.arange(per_side) >= per_side / 2).astype(int)
            positions = (np.repeat(half, per_side), np.tile(half, per_side))
            encoded["sift"] = np.stack([
                fisher_vector(self.pca.transform(d), positions, self.gmm)
                for d in blocks["sift"]
            ])
        return encoded

    def _fit_gate(self, F_id, F_ood):
        """Learn to detect the domain from SIFT Fisher vectors.

        The threshold is chosen from out-of-fold scores so that about
        MAX_ID_FALSE_GATE_RATE of ID training images lie above it.
        """
        F = np.concatenate([F_id, F_ood]).astype(np.float64)
        domain = np.r_[np.zeros(len(F_id)), np.ones(len(F_ood))]
        self.gate = LogisticRegression(
            C=10, class_weight="balanced", max_iter=1000
        )
        scores = cross_val_predict(
            self.gate, F, domain, cv=5, method="predict_proba"
        )[:, 1]
        self.domain_threshold = float(
            np.quantile(scores[domain == 0], 1 - MAX_ID_FALSE_GATE_RATE)
        )
        # Training diagnostics, reported by the evaluation script.
        above = scores > self.domain_threshold
        self.domain_gate_training_fpr = float(above[domain == 0].mean())
        self.domain_gate_training_tpr = float(above[domain == 1].mean())
        self.gate.fit(F, domain)

    def _distances(self, name, A, B):
        """Squared Euclidean for HOG, chi-square for histograms."""
        if name == "hog":
            return euclidean_distances(A, B, squared=True)
        return -additive_chi2_kernel(A, B)

    def _kernel(self, blocks):
        """Weighted average of one kernel per feature block.

        Fisher vectors use a linear kernel; the others use exp(-distance).
        """
        total = 0.0
        for name, block in blocks.items():
            train = self.train_blocks[name]
            if name == "sift":
                K = block @ train.T
            else:
                K = np.exp(
                    -self._distances(name, block, train)
                    / self.bandwidths[name]
                )
            total = total + KERNEL_WEIGHTS[name] * K
        return total / sum(KERNEL_WEIGHTS[name] for name in blocks)

    def _fit_svm(self, K, y, groups):
        """Train the SVM and a probability calibrator."""
        # The calibrator learns from scores on held-out folds.
        scores = np.zeros((len(y), len(self.classes_)))
        folds = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=RANDOM_STATE
        )
        for train, test in folds.split(K, y, groups):
            svm = SVC(C=SVM_C, kernel="precomputed")
            svm.fit(K[np.ix_(train, train)], y[train])
            scores[test] = svm.decision_function(K[np.ix_(test, train)])

        self.calibrator = LogisticRegression(max_iter=2000).fit(scores, y)
        self.classifier = SVC(C=SVM_C, kernel="precomputed").fit(K, y)

    def predict_domain(self, X):
        """Return 1 for images gated as OOD, otherwise 0."""
        if not USE_GATE:
            return np.zeros(len(X), dtype=np.int64)
        scores = self.gate.predict_proba(self._encode(X)["sift"])[:, 1]
        return (scores > self.domain_threshold).astype(np.int64)

    def predict_proba(self, X):
        """Class probabilities; uniform for gated images."""
        K = self._kernel(self._encode(X))
        probabilities = self.calibrator.predict_proba(
            self.classifier.decision_function(K)
        )
        probabilities[self.predict_domain(X) == 1] = 1.0 / len(self.classes_)
        return probabilities

    def predict(self, X):
        """Predicted classes; seeded random guesses for gated images."""
        predictions = self.classes_[self.predict_proba(X).argmax(axis=1)]
        gated = self.predict_domain(X) == 1
        guesses = np.random.default_rng(RANDOM_STATE).integers(
            0, len(self.classes_), size=len(predictions)
        )
        predictions[gated] = guesses[gated]
        return predictions


# ---------------------------------------------------------
# Assignment functions
# ---------------------------------------------------------

def learn(path_to_in_domain, path_to_out_domain):
    """Train a model. OOD class labels are never used."""
    id_paths, id_labels, class_to_idx = load_labeled_id_dataset(
        path_to_in_domain
    )
    ood_paths = get_image_paths(path_to_out_domain)
    if not ood_paths:
        raise ValueError("No OOD images found.")

    return HOGClassifier().fit(
        extract_dataset_features(id_paths),
        id_labels,
        extract_dataset_features(ood_paths),
        class_to_idx,
        extract_dataset_features(id_paths, flip=True) if USE_FLIP else None,
    )


def compute_accuracy(path_to_eval_folder, model):
    """Accuracy on a labeled folder, using the same steps for any domain."""
    paths, labels, class_to_idx = load_labeled_id_dataset(path_to_eval_folder)
    if class_to_idx != model.class_to_idx:
        raise ValueError("Evaluation classes do not match training classes.")
    predictions = model.predict(extract_dataset_features(paths))
    return float(accuracy_score(labels, predictions))