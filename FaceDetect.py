import cv2
import os

# --- Kiểm tra và tạo thư mục dataset ---
if not os.path.exists('dataset'):
    os.makedirs('dataset')

# --- Khởi tạo camera ---
cam = cv2.VideoCapture(0)
cam.set(3, 640)  # width
cam.set(4, 480)  # height

face_detector = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

face_id = input("\nEn3ter face id : ")
print("\nKhoi tao camera .....")
count = 0

while True:
    ret, frame = cam.read()
    if not ret:
        print("❌ Không thể truy cập camera.")
        break

    # Lật ảnh cho dễ nhìn
    img = cv2.flip(frame, 1)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        count += 1
        # Lưu ảnh khuôn mặt
        cv2.imwrite(f"dataset/User.{face_id}.{count}.jpg", gray[y:y+h, x:x+w])
        cv2.imshow("image", img)

    k = cv2.waitKey(100) & 0xFF
    if k == 27:  # ESC để thoát
        break
    elif count >= 30:  # chụp 30 ảnh
        break

print("\n✅ Hoàn tất thu thập ảnh, thoát camera.")
cam.release()
cv2.destroyAllWindows()
