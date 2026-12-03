
import cv2
import numpy as np
from .mask_utils import crop_black_padding, segment_bird_mask


# LUT Uniform LBP: 58 mau uniform + 1 bin non-uniform
def create_uniform_lbp_lut():
    lut = np.full(256, 58, dtype=np.uint8)
    index = 0

    for pattern in range(256):
        bits = [(pattern >> bit) & 1 for bit in range(8)]
        transitions = sum(
            bits[i] != bits[(i + 1) % 8]
            for i in range(8)
        )

        if transitions <= 2:
            lut[pattern] = index
            index += 1

    return lut


LBP_LUT = create_uniform_lbp_lut()


def extract_lbp_feature(image, mask=None):
    """Uniform LBP P=8, R=1; histogram 59 bins, L1 normalized."""

    if mask is None:
        roi, _ = crop_black_padding(image)
        mask = segment_bird_mask(roi)
    else:
        roi = image

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return np.zeros(59, dtype=np.float32)

    center = gray[1:-1, 1:-1]

    neighbors = [
        gray[:-2, :-2],       # top-left
        gray[:-2, 1:-1],      # top
        gray[:-2, 2:],        # top-right
        gray[1:-1, 2:],       # right
        gray[2:, 2:],         # bottom-right
        gray[2:, 1:-1],       # bottom
        gray[2:, :-2],        # bottom-left
        gray[1:-1, :-2]       # left
    ]

    lbp = np.zeros(center.shape, dtype=np.uint8)

    for bit, neighbor in enumerate(neighbors):
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)

    uniform_lbp = LBP_LUT[lbp]

    # Xu ly mask khong hop le, thong nhat voi Tru
    if mask is not None and mask.shape[:2] == gray.shape:
        valid_mask = mask[1:-1, 1:-1] > 0

        if np.any(valid_mask):
            values = uniform_lbp[valid_mask]
        else:
            values = uniform_lbp.ravel()
    else:
        values = uniform_lbp.ravel()

    hist = np.bincount(values, minlength=59).astype(np.float32)

    total = hist.sum()

    if total:
        hist /= total

    return hist


if __name__ == '__main__':
    path = 'dataset/Processed_Birds/bird_1.jpg'
    image = cv2.imread(path)

    if image is None:
        print('Khong doc duoc anh:', path)
    else:
        feature = extract_lbp_feature(image)
        print('LBP:', len(feature), 'chieu; tong histogram:', feature.sum())
        print(feature)
