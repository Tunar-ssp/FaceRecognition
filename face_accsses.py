import cv2 as cv
import numpy as np
import os 

def face_recognition():
    people=np.load('datas/trained/people.npy')
    predictions=np.array([])
    face_recognizer= cv.face.LBPHFaceRecognizer_create()
    face_recognizer.read('datas/trained/trained.yml')
    haar_cascade=cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_frontalface_alt2.xml')

    num_frames = 10
    video=cv.VideoCapture(0)
    while len(predictions) <=10:
        ret , frame=video.read()
        if not ret:
            continue
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        faces = haar_cascade.detectMultiScale(gray, 1.1, 4)
        

        for (x, y, w, h) in faces:

            roi = gray[y:y+h, x:x+w]
            label, confidence = face_recognizer.predict(roi)
            predictions = np.append(predictions, label)
            cv.imshow('Image',roi)
            print(predictions)
            cv.waitKey(100)
    video.release()
    cv.destroyAllWindows
    return predictions
    


face_recognition()