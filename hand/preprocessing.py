import cv2
import numpy as np

# moved from HOG_SVM_Gesture_Recognition/src/preprocessing.py

def segment_skin(image):
    """
    Segment skin using HSV color space.
    Args:
        image (numpy.ndarray): Input image (BGR).
    Returns:
        skin_mask (numpy.ndarray): Binary mask of skin.
        result (numpy.ndarray): Image with background masked out.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Define skin color range in HSV
    # These values might need tuning based on lighting and skin tone
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    
    # Morphological operations to remove noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=2)
    
    # Blur the mask to smooth edges
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    
    # Isolate skin in original image
    result = cv2.bitwise_and(image, image, mask=mask)
    
    return mask, result


def preprocess_hand_roi_for_hog(roi, min_area_ratio=0.04):
    """
    Prepare a webcam ROI so HOG features are closer to training data distribution.
    Returns:
        processed_bgr: BGR image suitable for compute_hog()
        debug_mask: skin mask for visualization
        hand_present: whether a valid hand-like region was found
    """
    mask, segmented = segment_skin(roi)
    h, w = mask.shape[:2]
    min_area = int(h * w * min_area_ratio)

    # Clean mask before contour extraction
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return segmented, clean, False

    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < min_area:
        return segmented, clean, False

    x, y, bw, bh = cv2.boundingRect(contour)
    pad = 12
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + bw + pad)
    y2 = min(h, y + bh + pad)

    hand_crop = segmented[y1:y2, x1:x2]
    if hand_crop.size == 0:
        return segmented, clean, False

    # Convert to grayscale binary silhouette to suppress texture/background noise
    gray = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Keep foreground as white where possible
    if np.mean(binary) > 127:
        binary = cv2.bitwise_not(binary)

    processed_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    return processed_bgr, clean, True
