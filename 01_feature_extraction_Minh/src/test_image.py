import cv2
import matplotlib.pyplot as plt
import os

# Đường dẫn thư mục chứa ảnh
image_folder = "dataset/images"

# Lấy danh sách ảnh
images = os.listdir(image_folder)

# Chọn ảnh đầu tiên
image_path = os.path.join(image_folder, images[0])

# Đọc ảnh
image = cv2.imread(image_path)

# Kiểm tra ảnh
if image is None:
    print("Không đọc được ảnh!")
else:
    print("Đọc ảnh thành công!")
    print("Tên ảnh:", images[0])
    print("Kích thước ảnh:", image.shape)

    # Chuyển BGR sang RGB để hiển thị đúng màu
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Hiển thị ảnh
    plt.imshow(image_rgb)
    plt.title(images[0])
    plt.axis("off")
    plt.show()