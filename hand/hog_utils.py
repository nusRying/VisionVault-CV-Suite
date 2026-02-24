from skimage.feature import hog
import cv2
import numpy as np

# original code moved from HOG_SVM_Gesture_Recognition/src/hog_utils.py

def compute_hog(image, pixels_per_cell=(8, 8), cells_per_block=(2, 2), orientations=9):
    """
    Compute HOG descriptor for a given image.
    Args:
        image (numpy.ndarray): Input image (BGR).
        pixels_per_cell (tuple): Size of a cell (w, h).
        cells_per_block (tuple): Number of cells in each block.
        orientations (int): Number of orientation bins.
    Returns:
        hog_features (numpy.ndarray): 1D array of features.
        hog_image (numpy.ndarray): Visualization of gradients (if available).
    """
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Resize to standard size (e.g., 64x128 for pedestrian, maybe 64x64 for hand)
    # We will assume caller handles resizing or pass fixed size here.
    # Let's resize to standard 64x64 to be safe.
    gray = cv2.resize(gray, (64, 64))
    
    hog_features, hog_image = hog(gray, orientations=orientations, 
                                  pixels_per_cell=pixels_per_cell,
                                  cells_per_block=cells_per_block, 
                                  visualize=True, 
                                  block_norm='L2-Hys')
    
    return hog_features, hog_image
