import cv2

import face_recognition

import pyttsx3

import time

import numpy as np

 

# Text-to-speech setup

engine = pyttsx3.init()

engine.setProperty('rate', 160)

 

# Known face data

known_face_encodings = []

known_face_names = []

 

# Load known faces

known_images = {

    "Kamlesh Gupta": "kamlesh gupta.JPG",

    "Pawan": "Pawan.jpg",

    "Poorvi": "Poorvi.jpg",


}

 

for name, path in known_images.items():

    image = face_recognition.load_image_file(path)

    encoding = face_recognition.face_encodings(image)[0]

    known_face_encodings.append(encoding)

    known_face_names.append(name)

 

# Use external camera

video_capture = cv2.VideoCapture(1)

 

# Track last appearance time and announcement

face_timestamps = {}

ANNOUNCE_DELAY = 25  # seconds

 

print("[INFO] Face recognition system started.")

 

while True:

    ret, frame = video_capture.read()

    if not ret:

        print("[ERROR] Could not read frame.")

        break

 

    current_time = time.time()

 

    face_locations = face_recognition.face_locations(frame)

    face_encodings = face_recognition.face_encodings(frame, face_locations)

 

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):

        distances = face_recognition.face_distance(known_face_encodings, face_encoding)

        best_match_index = np.argmin(distances)

        confidence = (1 - distances[best_match_index]) * 100

 

        if distances[best_match_index] < 0.5:

            name = known_face_names[best_match_index]

        else:

            name = "Unknown"

            confidence = 0

 

        # Check timestamp

        if name not in face_timestamps or current_time - face_timestamps[name] > ANNOUNCE_DELAY:

            face_timestamps[name] = current_time

 

            if name == "Unknown":

                print("[INFO] Unrecognized face detected. Please give your image.")

               

            else:

                print(f"[INFO] Recognized {name} with {confidence:.2f}% confidence.")

                engine.say(f"Hi {name}, we welcome you to the AI lab")

 

            engine.runAndWait()

 

        # Draw box

        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_DUPLEX, 0.9, color, 2)

 

    cv2.imshow("Video", frame)

 

    if cv2.waitKey(1) & 0xFF == ord('q'):

        print("[INFO] Quitting...")

        break

 

video_capture.release()

cv2.destroyAllWindows()

 