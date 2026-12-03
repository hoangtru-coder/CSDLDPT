
import os
import csv
import cv2
import numpy as np

from extract_all_features import extract_features

IMAGE_FOLDER = 'dataset/Filtered_Perched_Birds'
CSV_PATH = 'output/features.csv'
LIMIT = 100

# Doc du lieu Gallery
gallery = {}

with open(CSV_PATH, 'r', encoding='utf-8') as f:
    reader = csv.reader(f)
    next(reader)

    for row in reader:
        gallery[row[0]] = np.array(row[1:], dtype=np.float32)

image_files = sorted(gallery.keys())[:LIMIT]

total = 0
matched = 0
errors = 0
max_difference = 0.0

print('Bat dau doi chieu...')

for i, name in enumerate(image_files, 1):
    image_path = os.path.join(IMAGE_FOLDER, name)
    image = cv2.imread(image_path)

    if image is None:
        print('Khong doc duoc:', name)
        errors += 1
        continue

    try:
        single_vector = extract_features(image)
        gallery_vector = gallery[name]

        difference = np.max(
            np.abs(single_vector - gallery_vector)
        )

        max_difference = max(
            max_difference,
            float(difference)
        )

        if np.array_equal(single_vector, gallery_vector):
            matched += 1
        else:
            print('Vector khong khop:', name)

        total += 1

    except Exception as e:
        print('Loi:', name, e)
        errors += 1

    if i % 10 == 0 or i == len(image_files):
        print(f'Da kiem tra {i}/{len(image_files)} anh')

print('\n========== KET QUA ==========')
print('So anh kiem tra:', total)
print('Vector khop:', matched)
print('Anh loi:', errors)
print('Sai lech lon nhat:', max_difference)

if total == LIMIT and matched == LIMIT and errors == 0:
    print('\nKET LUAN: 100 ANH KHOP HOAN TOAN!')
else:
    print('\nKET LUAN: CAN KIEM TRA LAI!')
