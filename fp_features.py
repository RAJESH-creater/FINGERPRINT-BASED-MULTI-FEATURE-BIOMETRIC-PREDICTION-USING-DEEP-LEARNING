"""
fp_features.py  –  Shared fingerprint feature extraction
"""
import numpy as np
import cv2
from skimage.feature import hog, local_binary_pattern

def featurize(path_or_array):
    """
    Extract rich fingerprint features from a file path or grayscale numpy array.
    Returns a 1D float32 feature vector.
    """
    if isinstance(path_or_array, str):
        img = cv2.imread(path_or_array, cv2.IMREAD_GRAYSCALE)
    else:
        img = path_or_array.copy()
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if img is None or img.size == 0:
        return np.zeros(4443, dtype=np.float32)

    img = cv2.resize(img, (96, 96))
    img = cv2.equalizeHist(img)

    # HOG – shape/edge descriptor
    h1 = hog(img, 9, (8, 8), (2, 2), visualize=False)

    # LBP – micro-texture
    lbp = local_binary_pattern(img, 16, 2, 'uniform')
    l1, _ = np.histogram(lbp.ravel(), 18, (0, 18), density=True)

    # Gabor bank – ridge orientation & frequency
    gab = []
    for theta in [0, np.pi/4, np.pi/2, 3*np.pi/4]:
        for lam in [8, 16]:
            k = cv2.getGaborKernel((9, 9), 3.0, theta, lam, 0.5, 0, ktype=cv2.CV_32F)
            r = cv2.filter2D(img, cv2.CV_32F, k)
            gab += [float(r.mean()), float(r.std())]

    # Gradient orientation & magnitude histograms
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    ori = np.arctan2(gy, gx)
    oh, _ = np.histogram(ori.ravel(), 16, (-np.pi, np.pi), density=True)
    mh, _ = np.histogram(mag.ravel(), 16, (0, 400), density=True)

    # Spatial ridge density in 4×4 blocks
    _, bin_img = cv2.threshold(cv2.GaussianBlur(img, (5, 5), 0), 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bd = [np.sum(bin_img[i*24:(i+1)*24, j*24:(j+1)*24] == 0) / 576
          for i in range(4) for j in range(4)]

    # Harris corner density
    dst = cv2.cornerHarris(img.astype(np.float32), 2, 3, 0.04)
    cd = float(np.sum(dst > 0.01 * dst.max()) / dst.size)

    # Global stats
    gs = [float(img.mean()), float(img.std()),
          float(mag.mean()), float(mag.std()), float(cd)]

    return np.concatenate([h1, l1, gab, oh, mh, bd, gs]).astype(np.float32)


# ── Heuristic predictions for unlabeled attributes ────────────────────────
def heuristic_predictions(img_gray):
    """
    Estimate Age Group, Occupation, Stress Level, Skin Condition
    from ridge/texture features.
    Returns dict of {label: (value_str, confidence_int)}
    """
    img = cv2.resize(img_gray, (96, 96))
    img = cv2.equalizeHist(img)

    _, bin_img = cv2.threshold(cv2.GaussianBlur(img,(5,5),0), 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ridge_density = float(np.sum(bin_img == 0) / bin_img.size)

    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    mag_mean = float(mag.mean())
    mag_std  = float(mag.std())

    dst = cv2.cornerHarris(img.astype(np.float32), 2, 3, 0.04)
    corner_density = float(np.sum(dst > 0.01*dst.max()) / dst.size)

    # Ridge clarity score (0–1)
    clarity = np.clip((mag_mean - 20) / 200, 0, 1)

    # Age Group
    if ridge_density < 0.30:
        age = ("15–25 (Young Adult)",  74)
    elif ridge_density < 0.42:
        age = ("26–40 (Adult)",        70)
    elif ridge_density < 0.56:
        age = ("41–60 (Middle Aged)",  67)
    else:
        age = ("60+ (Senior)",         63)

    # Occupation
    if corner_density > 0.18 and mag_mean > 60:
        occ = ("Manual / Physical Worker",    66)
    elif corner_density > 0.12:
        occ = ("Technical / Skilled Worker",  64)
    else:
        occ = ("Office / Professional",       62)

    # Stress Level
    if mag_std > 80:
        stress = ("High Stress",     65)
    elif mag_std > 50:
        stress = ("Moderate Stress", 67)
    else:
        stress = ("Low Stress",      70)

    # Skin Condition
    if clarity > 0.65 and 0.30 < ridge_density < 0.58:
        skin = ("Normal / Healthy",     72)
    elif ridge_density < 0.25:
        skin = ("Dry Skin",             65)
    elif ridge_density > 0.65:
        skin = ("Oily / Sweaty Skin",   63)
    else:
        skin = ("Mixed Skin Type",      66)

    return {
        "age_group":  {"value": age[0],    "conf": age[1]},
        "occupation": {"value": occ[0],    "conf": occ[1]},
        "stress":     {"value": stress[0], "conf": stress[1]},
        "skin":       {"value": skin[0],   "conf": skin[1]},
    }
