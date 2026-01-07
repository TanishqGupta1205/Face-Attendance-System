import cv2
import numpy as np
import face_recognition
import csv 
from datetime import datetime

video_capture = cv2.VideoCapture(0)
video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

person1_image = face_recognition.load_image_file("faces/person1.jpg")
person1_encodings = face_recognition.face_encodings(person1_image)
if len(person1_encodings) == 0:
    print("❌ No face found in person1.jpg")
    exit()
person1_encoding = person1_encodings[0]

person2_image = face_recognition.load_image_file("faces/person2.jpg")
person2_encodings = face_recognition.face_encodings(person2_image)
if len(person2_encodings) == 0:
    print("❌ No face found in person2.jpg")
    exit()
person2_encoding = person2_encodings[0]


known_face_encodings = [person1_encoding, person2_encoding]
known_face_names = ["Person1", "Person2"]

students = known_face_names.copy()


now = datetime.now()
current_date = now.strftime("%Y-%m-%d")
f = open(f"{current_date}.csv", "w+", newline="")
lnwriter = csv.writer(f)

while True:
    ret, frame = video_capture.read()
    if not ret:
        print("⚠️ Failed to grab frame")
        continue

    small_frame = cv2.resize(frame, (0,0), fx=0.5, fy=0.5)

    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_small_frame, model="hog")

    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    for face_encoding in face_encodings:
        matches = face_recognition.compare_faces(
        known_face_encodings,
        face_encoding,
        tolerance=0.55
        )

        face_distance = face_recognition.face_distance(known_face_encodings, face_encoding)
        best_match_index = np.argmin(face_distance)

        if matches[best_match_index] and face_distance[best_match_index] < 0.55:

            name = known_face_names[best_match_index]

           
            cv2.putText(frame, name + " Present", (10,100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,0,0), 3, 2)

            if name in students:
                students.remove(name)
                now = datetime.now()
                current_time = now.strftime("%H:%M:%S")
                lnwriter.writerow([name, current_time])

    cv2.imshow("Attendance", cv2.resize(frame,(960,720)))

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
video_capture.release()
cv2.destroyAllWindows()
f.close()
