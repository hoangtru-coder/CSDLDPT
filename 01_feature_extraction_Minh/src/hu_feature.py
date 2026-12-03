
import cv2
import numpy as np
from .mask_utils import crop_black_padding, segment_bird_mask


def extract_hu_feature(image, mask=None):
   

    if mask is None:
        roi, _ = crop_black_padding(image)
        mask = segment_bird_mask(roi)

    # Chuyen mask ve dang nhi phan 0 va 1
    binary = (mask > 0).astype(np.uint8)

    # Tinh moments tren anh nhi phan
    moments = cv2.moments(binary, binaryImage=True)

    # Tinh 7 Hu Moments
    raw_hu = cv2.HuMoments(moments).flatten().astype(np.float64)

    # Signed log transform theo quy uoc Nguoi 1
    log_hu = np.zeros(7, dtype=np.float64)

    for i, val in enumerate(raw_hu):
        abs_v = abs(val)

        if abs_v > 1e-30:
            log_hu[i] = -np.sign(val) * np.log10(abs_v)
        else:
            log_hu[i] = 0.0

    return log_hu.astype(np.float32)


if __name__ == '__main__':
    path = 'dataset/Filtered_Perched_Birds/bird_0001_Red_winged_Blackbird.jpg'
    image = cv2.imread(path)

    if image is None:
        print('Khong doc duoc anh:', path)
    else:
        feature = extract_hu_feature(image)
        print('Hu:', len(feature), 'chieu')
        print(feature)
