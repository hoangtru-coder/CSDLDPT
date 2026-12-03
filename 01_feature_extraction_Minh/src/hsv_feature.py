
import cv2
import numpy as np
from .mask_utils import crop_black_padding, segment_bird_mask


def extract_hsv_feature(image, mask=None):
    """HSV 3D histogram 8x4x4=128 bins, L1-normalized, ưu tiên mask chim."""
    if mask is None:
        roi, crop_info = crop_black_padding(image)
        mask = segment_bird_mask(roi)
    else:
        roi = image

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    use_mask = mask
    if use_mask is not None and np.count_nonzero(use_mask) < 0.05 * roi.shape[0] * roi.shape[1]:
        use_mask = None

    hist = cv2.calcHist(
        [hsv], [0, 1, 2], use_mask,
        [8, 4, 4],
        [0, 180, 0, 256, 0, 256]
    ).astype(np.float32)

    total = float(hist.sum())

    return (hist.flatten() / total).astype(np.float32) if total else np.zeros(128, dtype=np.float32)


if __name__ == '__main__':
    path = 'dataset/Processed_Birds/bird_1.jpg'
    image = cv2.imread(path)

    if image is None:
        print('Khong doc duoc anh:', path)
    else:
        feature = extract_hsv_feature(image)
        print('HSV:', len(feature), 'chieu; tong histogram:', feature.sum())
        print(feature)
