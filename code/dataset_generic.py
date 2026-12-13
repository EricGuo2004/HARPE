import os
from pathlib import Path

import h5py
import numpy as np
import scipy.io
import scipy.sparse as sp
from sklearn.preprocessing import MinMaxScaler


DATASET_ALIASES = {
    "animal": "animal",
    "100leaves": "100leaves",
    "leaves100": "100leaves",
    "leaves 100": "100leaves",
    "aloi": "ALOI_100_7",
    "aloi_100_7": "ALOI_100_7",
    "aloi_100": "ALOI_100_7",
    "reuters_21578": "Reuters_21578",
    "reuters 21578": "Reuters_21578",
    "reuters": "Reuters_21578",
    "digit4k": "Digit4k",
    "digits4k": "Digit4k",
    "hdigit": "Hdigit",
    "mfeat": "Mfeat",
    "msrc_v6": "MSRC-v6",
    "msrc-v6": "MSRC-v6",
    "msrc6": "MSRC-v6",
    "msrc 6": "MSRC-v6",
    "orl": "ORL",
    "pieface": "PIE_face_10",
    "pie_face_10": "PIE_face_10",
    "pie-face-10": "PIE_face_10",
    "uci": "UCI_Digit6",
    "uci_digit6": "UCI_Digit6",
    "sources3": "3sources",
    "sources_3": "3sources",
    "3sources": "3sources",
    "vggface2_50": "VGGFace2-50",
    "vggface2-50": "VGGFace2-50",
}


def canonical_dataset_name(name: str) -> str:
    key = str(name).strip()
    lowered = key.lower()
    if lowered in DATASET_ALIASES:
        return DATASET_ALIASES[lowered]
    return key


def _to_dense(arr_like):
    arr = arr_like
    while isinstance(arr, np.ndarray) and arr.dtype == object:
        if arr.size == 0:
            return None
        arr = arr.reshape(-1)[0]
    if sp.issparse(arr):
        arr = arr.toarray()
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def _extract_label_np(data_dict):
    for key in ("Y", "y", "gt", "gnd", "label", "labels", "truelabel", "y0"):
        if key in data_dict:
            lb = np.array(data_dict[key])
            if lb.dtype == object and lb.size > 0:
                lb = np.array(lb.reshape(-1)[0])
            if lb.ndim > 1 and lb.shape[1] > 1:
                if key == "y0" and np.all(lb == lb[:, [0]]):
                    lb = lb[:, 0]
                elif key in ("label", "labels"):
                    lb = np.argmax(lb, axis=1) + 1
            lb = lb.reshape(-1).astype(np.int64)
            uniq = np.unique(lb)
            if uniq.min() == 1 and uniq.max() == len(uniq):
                lb = lb - 1
            return lb
    raise KeyError("No label key found in mat file.")


def _normalize_views(views):
    mm = MinMaxScaler()
    out = []
    for v in views:
        out.append(mm.fit_transform(v))
    return out


def _read_h5_mat(filepath):
    views = []
    with h5py.File(filepath, "r") as data:
        label = _extract_label_np(data)
        if "X" in data:
            refs = np.array(data["X"]).reshape(-1)
            for ref in refs:
                diff_view = _to_dense(np.array(data[ref]))
                if diff_view is None:
                    continue
                if diff_view.shape[0] != label.shape[0] and diff_view.shape[1] == label.shape[0]:
                    diff_view = diff_view.T
                views.append(diff_view)
        else:
            for key in ("data", "fea", "image_features", "class_text_features", "desc_text_features", "feature"):
                if key in data:
                    diff_view = _to_dense(np.array(data[key]))
                    if diff_view is None:
                        continue
                    if diff_view.shape[0] != label.shape[0] and diff_view.shape[1] == label.shape[0]:
                        diff_view = diff_view.T
                    views.append(diff_view)
    if not views:
        raise ValueError(f"No valid views found in {filepath}")
    return _normalize_views(views), label


def _read_scipy_mat(filepath):
    data = scipy.io.loadmat(filepath)
    label = _extract_label_np(data)
    views = []
    for key in ("X", "data", "fea"):
        if key in data:
            x_obj = data[key]
            if isinstance(x_obj, np.ndarray) and x_obj.dtype == object:
                for cell in x_obj.reshape(-1):
                    diff_view = _to_dense(cell)
                    if diff_view is None:
                        continue
                    if diff_view.shape[0] != label.shape[0] and diff_view.shape[1] == label.shape[0]:
                        diff_view = diff_view.T
                    views.append(diff_view)
            else:
                diff_view = _to_dense(x_obj)
                if diff_view is not None:
                    if diff_view.shape[0] != label.shape[0] and diff_view.shape[1] == label.shape[0]:
                        diff_view = diff_view.T
                    views.append(diff_view)
            break
    if not views:
        for key in ("image_features", "class_text_features", "desc_text_features", "feature"):
            if key in data:
                diff_view = _to_dense(data[key])
                if diff_view is None:
                    continue
                if diff_view.shape[0] != label.shape[0] and diff_view.shape[1] == label.shape[0]:
                    diff_view = diff_view.T
                views.append(diff_view)
    if not views:
        raise ValueError(f"No valid views found in {filepath}")
    return _normalize_views(views), label


def load_mat_views_labels(filepath, max_views=None):
    filepath = str(filepath)
    try:
        views, labels = _read_h5_mat(filepath)
    except OSError:
        views, labels = _read_scipy_mat(filepath)
    if max_views is not None:
        views = views[:max_views]
    if len(views) == 0:
        raise ValueError("No views loaded.")
    return views, labels


def resolve_dataset_mat_path(dataset_name, search_dirs=None):
    canonical = canonical_dataset_name(dataset_name)
    if search_dirs is None:
        root = Path(__file__).resolve().parent
        search_dirs = [
            # Shared benchmark data live at imvc_new/Dataset.
            root.parent / "Dataset",
            root / "Dataset",
            root / "_tmp_mvdata",
            root / "data",
            root / "datasets",
        ]
    for base in search_dirs:
        mat_path = Path(base) / f"{canonical}.mat"
        if mat_path.exists():
            return str(mat_path)
    tried = [str(Path(d) / f"{canonical}.mat") for d in search_dirs]
    raise FileNotFoundError(f"Cannot find {canonical}.mat. Tried: {tried}")


def load_dataset_by_name(dataset_name, search_dirs=None, max_views=None):
    filepath = resolve_dataset_mat_path(dataset_name, search_dirs=search_dirs)
    return load_mat_views_labels(filepath, max_views=max_views)


def build_missing_matrix(num_samples, num_views, missing_rate, seed=1):
    rng = np.random.default_rng(seed)
    mask = np.ones((num_samples, num_views), dtype=np.float32)
    miss_begin = int((1 - missing_rate) * num_samples)
    for i in range(miss_begin, num_samples):
        missdata = rng.integers(0, num_views, size=max(1, num_views - 1))
        mask[i, missdata] = 0
    return mask
