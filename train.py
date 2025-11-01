import cv2 as cv
import numpy as np
import os
def face_train():
    images,labels=[],[]
    dataset_path='datas/datapath'
    for label , username in enumerate(os.listdir(dataset_path)):
        username_folder=os.path.join(dataset_path,username)
        for img in os.listdir(username_folder):
            img_path=os.path.join(username_folder,img)
            gray=cv.cvtColor(cv.imread(img_path),cv.COLOR_BGR2GRAY)
            images.append(gray)
            labels.append(label)
    images=np.array(images,dtype='object')
    labels=np.array(labels)

    


    face_recognizer= cv.face.LBPHFaceRecognizer_create()

    face_recognizer.train(images,labels)
    if not os.path.exists('datas/trained'):
        os.makedirs('datas/trained')
    face_recognizer.save(f'datas/trained/trained.yml')
    people = os.listdir(dataset_path)
    np.save('datas/trained/people.npy', people)
    

face_train()






    



    