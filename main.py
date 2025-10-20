import cv2
import numpy as np
from time import sleep

# ===============================
# CONFIGURATION
# ===============================
MIN_WIDTH = 80          # Minimum rectangle width
MIN_HEIGHT = 80         # Minimum rectangle height
OFFSET = 6              # Pixel offset for counting line
LINE_POSITION = 550     # Counting line Y-position
FRAME_RATE = 60         # FPS of the video
VIDEO_PATH = "video.mp4"  # Path to input video

# ===============================
# INITIALIZATION
# ===============================
detections = []
vehicle_count = 0

# Initialize video capture
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise IOError(f"❌ Cannot open video file: {VIDEO_PATH}")

# Create background subtractor (stable for traffic scenes)
bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=50)

# ===============================
# UTILITY FUNCTIONS
# ===============================
def get_center(x: int, y: int, w: int, h: int):
    """Return center coordinates of a rectangle."""
    return x + w // 2, y + h // 2


def draw_text(frame, text, position, color=(0, 0, 255), size=1, thickness=2):
    """Draw readable overlay text."""
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, size, color, thickness, cv2.LINE_AA)


def process_frame(frame):
    """Convert frame to grayscale, blur, and apply background subtraction."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 5)
    mask = bg_subtractor.apply(blur)
    dilated = cv2.dilate(mask, np.ones((5, 5)), iterations=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, kernel, iterations=2)
    return closed


# ===============================
# MAIN LOOP
# ===============================
while True:
    ret, frame = cap.read()
    if not ret:
        print("✅ Video processing complete.")
        break

    sleep(1 / FRAME_RATE)

    processed = process_frame(frame)
    contours, _ = cv2.findContours(processed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    # Draw counting line
    cv2.line(frame, (25, LINE_POSITION), (frame.shape[1] - 25, LINE_POSITION), (255, 127, 0), 3)

    for contour in contours:
        (x, y, w, h) = cv2.boundingRect(contour)
        if w < MIN_WIDTH or h < MIN_HEIGHT:
            continue

        # Draw bounding box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        center = get_center(x, y, w, h)
        detections.append(center)
        cv2.circle(frame, center, 4, (0, 0, 255), -1)

    # Count vehicles crossing the line
    for (cx, cy) in detections[:]:
        if (LINE_POSITION - OFFSET) < cy < (LINE_POSITION + OFFSET):
            vehicle_count += 1
            detections.remove((cx, cy))
            cv2.line(frame, (25, LINE_POSITION), (frame.shape[1] - 25, LINE_POSITION), (0, 127, 255), 3)
            print(f"🚗 Vehicle #{vehicle_count} detected at line")

    # ===============================
    # DISPLAY
    # ===============================
    # draw_text(frame, f"Omor Faruk", (420, 70), color=(0, 0, 255), size=2, thickness=5)
    text = f"VEHICLE COUNT: {vehicle_count}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.9       # smaller text
    thickness = 2          # thinner outline
    color = (0, 255, 255)  # 💛 yellow — change to any RGB, e.g. (255, 0, 0) = blue

    # Measure text size to center horizontally
    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)
    frame_height, frame_width = frame.shape[:2]
    x = (frame_width - text_width) // 2
    y = 20 + text_height

    # Draw centered text
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)

    cv2.imshow("Vehicle Detection", frame)
    cv2.imshow("Mask", processed)

    # Exit on ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

# ===============================
# CLEANUP
# ===============================
cap.release()
cv2.destroyAllWindows()
print(f"✅ Total Vehicles Counted: {vehicle_count}")
