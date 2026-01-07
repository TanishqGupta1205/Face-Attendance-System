import cv2
import face_recognition

# Open camera
cap = cv2.VideoCapture(0)

# Force camera resolution (IMPORTANT)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("📷 Camera started. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Camera frame not received")
        continue

    # Resize less aggressively (KEY FIX)
    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)

    # Convert to RGB
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_recognition.face_locations(
        rgb_small_frame,
        model="hog"
    )

    # Debug print
    print("Faces:", len(face_locations))

    # Draw rectangles (scaled back)
    for (top, right, bottom, left) in face_locations:
        top *= 2
        right *= 2
        bottom *= 2
        left *= 2

        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0, 255, 0),
            2
        )

    # Show face count on screen
    cv2.putText(
        frame,
        f"Faces: {len(face_locations)}",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Display full-size window
    cv2.imshow("Face Detection Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
