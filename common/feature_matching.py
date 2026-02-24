import cv2
import numpy as np

class FeatureMatcher:
    def __init__(self, n_features=2000):
        """
        Initialize ORB feature detector.
        Args:
            n_features (int): Maximum number of features to retain.
        """
        self.orb = cv2.ORB_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def detect_and_compute(self, image):
        """
        Detect keypoints and compute descriptors using ORB.
        Args:
            image (numpy.ndarray): Input image (grayscale or color).
        Returns:
            keypoints (list): List of cv2.KeyPoint objects.
            descriptors (numpy.ndarray): Descriptors corresponding to keypoints.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        return keypoints, descriptors

    def match_features(self, desc1, desc2, ratio_thresh=0.75):
        """
        Match descriptors from two images using KNN and Lowe's ratio test.
        Args:
            desc1 (numpy.ndarray): Descriptors from first image.
            desc2 (numpy.ndarray): Descriptors from second image.
            ratio_thresh (float): Lowe's ratio test threshold.
        Returns:
            good_matches (list): List of cv2.DMatch objects passing the ratio test.
        """
        if desc1 is None or desc2 is None:
            return []

        # KNN matching with k=2
        matches = self.matcher.knnMatch(desc1, desc2, k=2)

        good_matches = []
        for m, n in matches:
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)
        
        return good_matches
