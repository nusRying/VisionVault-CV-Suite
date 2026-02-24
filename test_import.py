try:
    import face_recognition
    print("SUCCESS: face_recognition imported")
except ImportError as e:
    print(f"ERROR: {e}")
except Exception as e:
    print(f"EXCEPTION: {e}")
