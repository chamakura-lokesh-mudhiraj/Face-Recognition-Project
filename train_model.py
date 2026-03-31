import cv2
import numpy as np
from PIL import Image
import os

path = 'dataset'

recognizer = cv2.face.LBPHFaceRecognizer_create()
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

faces = []
ids = []
label_ids = {}
current_id = 0

for root, dirs, files in os.walk(path):
    for dir_name in dirs:
        label_ids[dir_name] = current_id
        current_id += 1

for person, id_ in label_ids.items():
    person_path = os.path.join(path, person)
    for image_name in os.listdir(person_path):
        img_path = os.path.join(person_path, image_name)
        img = Image.open(img_path).convert('L')
        img_np = np.array(img, 'uint8')

        faces_detected = detector.detectMultiScale(img_np)

        for (x,y,w,h) in faces_detected:
            faces.append(img_np[y:y+h, x:x+w])
            ids.append(id_)

recognizer.train(faces, np.array(ids))
recognizer.save('trainer/trainer.yml')

print("Training Completed")