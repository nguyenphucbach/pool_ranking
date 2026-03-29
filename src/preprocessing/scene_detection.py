import cv2


class SceneDetector:
    def __init__(self):
        pass

    def process(self, frame):
        # Convert to grayscale (placeholder for now)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Convert back to BGR so display still works
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)