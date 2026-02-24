import mediapipe as mp
try:
    print(f"Mediapipe version: {mp.__version__}")
    print(f"Has solutions: {hasattr(mp, 'solutions')}")
    import mediapipe.solutions.hands as mp_hands
    print("Imported hands successfully")
except Exception as e:
    print(f"Caught exception: {e}")
