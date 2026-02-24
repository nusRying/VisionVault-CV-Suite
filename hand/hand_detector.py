import site
import sys

import cv2

# same logic as before to avoid user-site issues

def _remove_user_site_from_path():
    try:
        user_sites = site.getusersitepackages()
    except Exception:
        user_sites = []

    if isinstance(user_sites, str):
        user_sites = [user_sites]

    for p in user_sites:
        while p in sys.path:
            sys.path.remove(p)


_remove_user_site_from_path()

import mediapipe as mp


class HandDetector:
    def __init__(
        self,
        mode=False,
        max_hands=2,
        detection_con=0.5,
        track_con=0.5,
        model_complexity=0,
    ):
        self.mode = mode
        self.max_hands = max_hands
        self.detection_con = detection_con
        self.track_con = track_con
        self.model_complexity = model_complexity

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.max_hands,
            model_complexity=self.model_complexity,
            min_detection_confidence=self.detection_con,
            min_tracking_confidence=self.track_con
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.results = None

    def find_hands(self, img, draw=True):
        """
        Processes the image to find hands and optionally draws landmarks.
        """
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(img_rgb)

        if self.results.multi_hand_landmarks:
            for hand_lms in self.results.multi_hand_landmarks:
                if draw:
                    self.mp_draw.draw_landmarks(img, hand_lms, self.mp_hands.HAND_CONNECTIONS)
        
        return img

    def find_positions(self, img, hand_no=0, draw=True):
        """
        Returns a list of landmarks for a specific hand.
        List format: [id, x, y, z] (normalized coordinates unless pixel scaling is applied, here we keep normalized for ML)
        Actually, for drawing we often need pixel coords, but for ML we want normalized relative coords.
        This function will return normalized coordinates for ML usage.
        """
        lm_list = []
        if self.results.multi_hand_landmarks:
            if hand_no < len(self.results.multi_hand_landmarks):
                my_hand = self.results.multi_hand_landmarks[hand_no]
                for id, lm in enumerate(my_hand.landmark):
                    # We store normalized coordinates (0.0 to 1.0)
                    lm_list.append([lm.x, lm.y, lm.z])
        return lm_list

    def find_positions_pixels(self, img, hand_no=0):
        """
        Returns landmarks in pixel coordinates for drawing/interaction.
        """
        kp_list = []
        h, w, c = img.shape
        if self.results.multi_hand_landmarks:
             if hand_no < len(self.results.multi_hand_landmarks):
                my_hand = self.results.multi_hand_landmarks[hand_no]
                for id, lm in enumerate(my_hand.landmark):
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    kp_list.append([id, cx, cy])
        return kp_list
