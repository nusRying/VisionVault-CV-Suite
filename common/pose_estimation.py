import cv2
import numpy as np

class PoseEstimator:
    def __init__(self, K, dist_coeffs=None):
        """
        Initialize Pose Estimator.
        Args:
            K (numpy.ndarray): Camera calibration matrix (3x3).
            dist_coeffs (numpy.ndarray | None): Distortion coefficients.
        """
        self.K = K
        if dist_coeffs is None:
            self.dist_coeffs = None
        else:
            self.dist_coeffs = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1, 1)

    def estimate_pose(self, pts1, pts2):
        """
        Estimate relative pose (R, t) from matched points using Essential Matrix.
        Args:
            pts1 (numpy.ndarray): Points in first image (Nx2).
            pts2 (numpy.ndarray): Points in second image (Nx2).
        Returns:
            R (numpy.ndarray): Rotation matrix.
            t (numpy.ndarray): Translation vector.
            mask (numpy.ndarray): Mask of inliers used for estimation.
        """
        if self.dist_coeffs is not None and self.dist_coeffs.size > 0:
            pts1_u = cv2.undistortPoints(pts1.reshape(-1, 1, 2), self.K, self.dist_coeffs)
            pts2_u = cv2.undistortPoints(pts2.reshape(-1, 1, 2), self.K, self.dist_coeffs)
            E, mask = cv2.findEssentialMat(
                pts1_u,
                pts2_u,
                focal=1.0,
                pp=(0.0, 0.0),
                method=cv2.RANSAC,
                prob=0.999,
                threshold=0.001,
            )
        else:
            # Estimate Essential Matrix using RANSAC
            E, mask = cv2.findEssentialMat(
                pts1, pts2, self.K, method=cv2.RANSAC, prob=0.999, threshold=1.0
            )
        
        if E is None:
            return None, None, None
            
        if self.dist_coeffs is not None and self.dist_coeffs.size > 0:
            points, R, t, mask_pose = cv2.recoverPose(E, pts1_u, pts2_u, mask=mask)
        else:
            # Recover relative pose from Essential Matrix
            points, R, t, mask_pose = cv2.recoverPose(E, pts1, pts2, self.K, mask=mask)
        
        return R, t, mask
