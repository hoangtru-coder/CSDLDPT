

import os
import csv
import cv2
import numpy as np

from .feature_pipeline import extract_features

IMAGE_FOLDER = 'dataset/Filtered_Perched_Birds'
OUTPUT_FILE = 'output/features.csv'

GLCM_NAMES = [
    'Contrast',
    'Dissimilarity',
    'Homogeneity',
    'ASM',
    'Energy',
    'Correlation'
]


# Trich xuat dac trung cho mot anh



# Trich xuat dac trung cho toan bo dataset
def main():
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    if not os.path.isdir(IMAGE_FOLDER):
        raise FileNotFoundError(
            f'Khong tim thay thu muc anh: {IMAGE_FOLDER}'
        )

    image_files = sorted(
        f for f in os.listdir(IMAGE_FOLDER)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    )

    all_rows = []

    print('Bat dau trich xuat...')

    for i, name in enumerate(image_files, 1):
        path = os.path.join(IMAGE_FOLDER, name)

        image = cv2.imread(path)

        if image is None:
            print('Khong doc duoc anh:', name)
            continue

        try:
            vec = extract_features(image)
            all_rows.append([name] + vec.tolist())

        except Exception as e:
            print(f'Loi khi xu ly {name}: {e}')
            continue

        if i % 100 == 0 or i == len(image_files):
            print(f'Da trich xuat {i}/{len(image_files)} anh')

    # Tao ten cac cot CSV
    columns = ['image_name']

    columns += [
        f'HSV_{i}' for i in range(1, 129)
    ]

    columns += [
        f'LBP_{i}' for i in range(1, 60)
    ]

    columns += [
        f'HU_{i}' for i in range(1, 8)
    ]

    columns += [
        f'GLCM_{name}' for name in GLCM_NAMES
    ]

    # Ghi ket qua ra CSV
    with open(OUTPUT_FILE, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(all_rows)

    print('\nTrich xuat xong!')
    print('So anh:', len(all_rows))
    print('So chieu vector:', len(columns) - 1)
    print('HSV: 128 | LBP: 59 | HU: 7 | GLCM: 6')
    print('File ket qua:', OUTPUT_FILE)


if __name__ == '__main__':
    main()
