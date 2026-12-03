
import cv2
import numpy as np

from .mask_utils import crop_black_padding, segment_bird_mask
from .hsv_feature import extract_hsv_feature
from .lbp_feature import extract_lbp_feature
from .hu_feature import extract_hu_feature
from .glcm_feature import extract_glcm_feature

def extract_features(image):
    if image is None:
        raise ValueError('Khong doc duoc anh')

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Anh phai co 3 kenh mau BGR')

    # Cat vien den
    roi, _ = crop_black_padding(image)

    # Tao mask chim
    mask = segment_bird_mask(roi)

    # Trich xuat 4 nhom dac trung
    hsv = extract_hsv_feature(roi, mask)
    lbp = extract_lbp_feature(roi, mask)
    hu = extract_hu_feature(roi, mask)
    glcm = extract_glcm_feature(roi, mask)

    # Ghep thanh vector 200 chieu
    vec = np.concatenate([
        hsv,
        lbp,
        hu,
        glcm
    ]).astype(np.float32)

    if vec.shape != (200,):
        raise ValueError(
            f'Vector co kich thuoc {vec.shape}, expected 200'
        )

    if not np.isfinite(vec).all():
        raise ValueError('Vector co NaN hoac Inf')

    return vec


def extract_image_features(image_path):
    # Doc anh tu duong dan
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f'Khong doc duoc anh: {image_path}'
        )

    return extract_features(image)
