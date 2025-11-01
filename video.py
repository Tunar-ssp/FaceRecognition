import cv2 as cv
import os
import time
def sample_taker(username):
    datapath=f'datas/datapath/{username}'
    if not os.path.exists(datapath):
        os.makedirs(datapath)
    for i in range(3, 0, -1):       
        print(f"Starting in {i}...")
        time.sleep(1)
    return video_sample_taker(username,datapath)



def video_sample_taker(username,datapath):

    

    video = cv.VideoCapture(0)


    print("Go!")

    haar_cascade = cv.CascadeClassifier(cv.data.haarcascades + 'haarcascade_frontalface_alt2.xml')

    count = 0
    max_image=30
    while True:
        time.sleep(0.3)
        ret, frame = video.read()
        
        if not ret:
            quit()
        cv.imshow("video", frame)
        if cv.waitKey(1) & 0xFF == ord('q'):
            break
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)


        faces_rect = haar_cascade.detectMultiScale(gray,1.1,4)
        if count>=max_image:
            print('Done')
            break
        for (x,y,w,h) in faces_rect:
            faces_roi=gray[y:y+h,x:x+w]
            image_path=os.path.join(datapath,f'{count}.png')
            cv.imwrite(image_path,faces_roi)
            count+=1
            print(f'Image Taken{count}/{max_image}')


            rec =cv.rectangle(frame,(x,y),(x+w,y+h),255,thickness=2)
        try:
            cv.imshow('Ou',rec)
        except:
            cv.imshow('frame',frame)
        
        

            


    video.release()
    cv.destroyAllWindows()
    return datapath