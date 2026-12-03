

import cv2
import numpy as np

from extract_all_features import extract_features

image_path = 'dataset/Filtered_Perched_Birds/bird_0001_Red_winged_Blackbird.jpg'

image = cv2.imread(image_path)

features = extract_features(image)

print('So chieu:', len(features))
print('Kieu du lieu:', features.dtype)
print('Khong co NaN/Inf:', np.isfinite(features).all())
print('So gia tri bang 0:', np.sum(features == 0))

print('\nTrich xuat thanh cong!')
