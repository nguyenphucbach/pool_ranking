import cv2


def open_video(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    return cap


def read_frame(cap):
    ret, frame = cap.read()
    return ret, frame


def show_frame(window_name, frame):
    cv2.imshow(window_name, frame)


def close_video(cap):
    cap.release()
    cv2.destroyAllWindows()