import cv2

cap = cv2.VideoCapture("data/raw/pool_extract2.mp4")

count = 804
frame_id = 804 

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # save every 300 frames (~10 sec)
    if frame_id % 600 == 0:
        cv2.imwrite(f"frames/frame_{count}.jpg", frame)
        count += 1

    frame_id += 1

cap.release()