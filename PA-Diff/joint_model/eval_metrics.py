"""
eval_metrics.py — Non-Reference underwater image quality metrics.

Implements UCIQE and UIQM using ONLY numpy (no OpenCV dependency).

    UCIQE  (Underwater Color Image Quality Evaluation)
        Yang, M. & Sowmya, A. (2015), IEEE Trans. Image Processing.

    UIQM   (Underwater Image Quality Measure)
        Panetta, K., Gao, C. & Agaian, S. (2015), IEEE J. Oceanic Eng.

Both metrics return a scalar score — higher is better.
"""

import numpy as np


# =============================================================================
# Colour-space conversions (pure numpy, no OpenCV)
# =============================================================================

def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 image (H×W×3) → CIE-LAB float64 (H×W×3)."""
    # 1. Normalise to [0, 1] and linearise (inverse sRGB gamma)
    srgb = rgb.astype(np.float64) / 255.0
    mask = srgb > 0.04045
    linear = np.where(mask, ((srgb + 0.055) / 1.055) ** 2.4, srgb / 12.92)

    # 2. Linear RGB → XYZ  (D65 illuminant)
    R, G, B = linear[:, :, 0], linear[:, :, 1], linear[:, :, 2]
    X = 0.4124564 * R + 0.3575761 * G + 0.1804375 * B
    Y = 0.2126729 * R + 0.7151522 * G + 0.0721750 * B
    Z = 0.0193339 * R + 0.1191920 * G + 0.9503041 * B

    # 3. XYZ → LAB  (D65 white point: Xn=0.95047, Yn=1.0, Zn=1.08883)
    X /= 0.95047
    Z /= 1.08883

    def _f(t):
        delta = 6.0 / 29.0
        return np.where(t > delta ** 3, t ** (1.0 / 3.0),
                        t / (3.0 * delta ** 2) + 4.0 / 29.0)

    fX, fY, fZ = _f(X), _f(Y), _f(Z)
    L = 116.0 * fY - 16.0
    a = 500.0 * (fX - fY)
    b = 200.0 * (fY - fZ)

    return np.stack([L, a, b], axis=-1)


def _rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 image (H×W×3) → HSV float64 (H×W×3), S/V in [0,255]."""
    img = rgb.astype(np.float64)
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    cmax = np.maximum(np.maximum(R, G), B)
    cmin = np.minimum(np.minimum(R, G), B)
    delta = cmax - cmin + 1e-10

    # Saturation (0–255 scale to match OpenCV convention)
    S = np.where(cmax > 0, (delta / (cmax + 1e-10)) * 255.0, 0.0)
    V = cmax  # Value stays in [0, 255]

    # Hue (not needed for metrics but included for completeness)
    H = np.zeros_like(R)

    return np.stack([H, S, V], axis=-1)


def _rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB uint8 image → grayscale float64 (H×W)."""
    return (0.299 * rgb[:, :, 0].astype(np.float64) +
            0.587 * rgb[:, :, 1].astype(np.float64) +
            0.114 * rgb[:, :, 2].astype(np.float64))


def _sobel(channel: np.ndarray) -> np.ndarray:
    """Apply Sobel filter (magnitude) on a 2-D float array. Pure numpy."""
    # Sobel kernels
    # Gx                      Gy
    # -1  0  +1               -1 -2 -1
    # -2  0  +2                0  0  0
    # +1  0  +1               +1 +2 +1

    # Pad with zeros
    padded = np.pad(channel, 1, mode='edge')
    h, w = channel.shape

    # Horizontal gradient
    gx = (-1 * padded[0:h, 0:w] + 1 * padded[0:h, 2:w + 2] +
          -2 * padded[1:h + 1, 0:w] + 2 * padded[1:h + 1, 2:w + 2] +
          -1 * padded[2:h + 2, 0:w] + 1 * padded[2:h + 2, 2:w + 2])

    # Vertical gradient
    gy = (-1 * padded[0:h, 0:w] - 2 * padded[0:h, 1:w + 1] - 1 * padded[0:h, 2:w + 2] +
           1 * padded[2:h + 2, 0:w] + 2 * padded[2:h + 2, 1:w + 1] + 1 * padded[2:h + 2, 2:w + 2])

    return np.sqrt(gx ** 2 + gy ** 2)


# =============================================================================
# UCIQE — Underwater Color Image Quality Evaluation
# =============================================================================
def get_uciqe(image_rgb: np.ndarray) -> float:
    """
    Compute UCIQE for a single RGB image (uint8, shape H×W×3).

    UCIQE = c1 × σ_c  +  c2 × con_l  +  c3 × μ_s
    """
    c1, c2, c3 = 0.4680, 0.2745, 0.2576

    # LAB conversion
    lab = _rgb_to_lab(image_rgb)
    L = lab[:, :, 0]
    a = lab[:, :, 1]
    b = lab[:, :, 2]

    # Chroma = sqrt(a² + b²)
    chroma = np.sqrt(a ** 2 + b ** 2)
    sigma_c = np.std(chroma)

    # Contrast of luminance (top 1% − bottom 1%)
    L_sorted = np.sort(L.flatten())
    n = len(L_sorted)
    top_1 = np.mean(L_sorted[int(n * 0.99):])
    bot_1 = np.mean(L_sorted[:max(int(n * 0.01), 1)])
    con_l = top_1 - bot_1

    # Saturation from HSV
    hsv = _rgb_to_hsv(image_rgb)
    S = hsv[:, :, 1]
    mu_s = np.mean(S)

    uciqe = c1 * sigma_c + c2 * con_l + c3 * mu_s
    return float(uciqe)


# =============================================================================
# UIQM — Underwater Image Quality Measure
# =============================================================================
def _uicm(image_rgb: np.ndarray) -> float:
    """UICM: Underwater Image Colorfulness Measure."""
    R = image_rgb[:, :, 0].astype(np.float64)
    G = image_rgb[:, :, 1].astype(np.float64)
    B = image_rgb[:, :, 2].astype(np.float64)

    rg = R - G
    yb = (R + G) / 2.0 - B

    mu_rg = np.mean(rg)
    mu_yb = np.mean(yb)
    sigma_rg = np.std(rg)
    sigma_yb = np.std(yb)

    uicm = -0.0268 * np.sqrt(mu_rg ** 2 + mu_yb ** 2) + \
            0.1586 * np.sqrt(sigma_rg ** 2 + sigma_yb ** 2)
    return float(uicm)


def _uism(image_rgb: np.ndarray) -> float:
    """UISM: Underwater Image Sharpness Measure."""
    def _eme(channel: np.ndarray, block_size: int = 8) -> float:
        h, w = channel.shape
        bh = h // block_size
        bw = w // block_size
        if bh == 0 or bw == 0:
            return 0.0

        eme_val = 0.0
        k = 0
        for i in range(bh):
            for j in range(bw):
                block = channel[i * block_size:(i + 1) * block_size,
                                j * block_size:(j + 1) * block_size]
                b_max = np.max(block)
                b_min = np.min(block)
                if b_min > 0 and b_max > 0:
                    eme_val += 20.0 * np.log(b_max / b_min + 1e-8)
                k += 1
        return eme_val / max(k, 1)

    R = image_rgb[:, :, 0].astype(np.float64)
    G = image_rgb[:, :, 1].astype(np.float64)
    B = image_rgb[:, :, 2].astype(np.float64)

    Rs = np.abs(_sobel(R))
    Gs = np.abs(_sobel(G))
    Bs = np.abs(_sobel(B))

    edge_map = 0.299 * Rs + 0.587 * Gs + 0.114 * Bs
    edge_map = (edge_map / (edge_map.max() + 1e-8) * 255).astype(np.uint8)

    return _eme(edge_map, block_size=8)


def _uiconm(image_rgb: np.ndarray, block_size: int = 8) -> float:
    """UIConM: Underwater Image Contrast Measure."""
    gray = _rgb_to_gray(image_rgb)
    h, w = gray.shape
    bh = h // block_size
    bw = w // block_size
    if bh == 0 or bw == 0:
        return 0.0

    plip_lambda = 1026.0
    plip_gamma = 1026.0
    alpha = 1.0

    val = 0.0
    k = 0
    for i in range(bh):
        for j in range(bw):
            block = gray[i * block_size:(i + 1) * block_size,
                         j * block_size:(j + 1) * block_size]
            b_max = np.max(block)
            b_min = np.min(block)

            top = plip_lambda * (b_max - b_min)
            bot = plip_gamma * (b_max + b_min) + b_max * b_min + 1e-8
            contrast = top / bot

            if contrast > 0:
                val += (contrast ** alpha) * np.log(contrast + 1e-8)
            k += 1

    return float(val / max(k, 1))


def get_uiqm(image_rgb: np.ndarray) -> float:
    """
    Compute UIQM for a single RGB image (uint8, shape H×W×3).

    UIQM = c1 × UICM  +  c2 × UISM  +  c3 × UIConM
    """
    c1, c2, c3 = 0.0282, 0.2953, 3.5753

    uicm   = _uicm(image_rgb)
    uism   = _uism(image_rgb)
    uiconm = _uiconm(image_rgb)

    uiqm = c1 * uicm + c2 * uism + c3 * uiconm
    return float(uiqm)
