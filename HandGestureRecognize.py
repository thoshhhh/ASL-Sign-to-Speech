from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
from tkinter.filedialog import askopenfilename
import cv2
import random
import numpy as np
from keras.utils.np_utils import to_categorical
from keras.layers import MaxPooling2D
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Convolution2D
from keras.models import Sequential
from keras.models import model_from_json
from keras.models import Sequential, model_from_json
from keras.layers import LSTM, Dense, Dropout
from keras.optimizers import Adam
import pickle
import os
import imutils
from gtts import gTTS   
from playsound import playsound
import os
from threading import Thread
from PIL import Image, ImageTk


main = tkinter.Tk()
main.title("ASL Recognition")
main.geometry("1300x1200")
# Load the image and resize it to fit the window
image = Image.open("background.png")
image = image.resize((1300, 1000), Image.ANTIALIAS)
bg_image = ImageTk.PhotoImage(image)

# Create a label to hold the background image
background_label = tkinter.Label(main, image=bg_image)
background_label.place(relwidth=1, relheight=1)

global filename
global classifier

bg = None
playcount = 0

names = ['Bye', 'Hello', 'No', 'Perfect', 'Thank You', 'Yes','ZNo Gesture']

def getID(name):
    index = 0
    for i in range(len(names)):
        if names[i] == name:
            index = i
            break
    return index  


bgModel = cv2.createBackgroundSubtractorMOG2(0, 50)

def deleteDirectory():
    filelist = [ f for f in os.listdir('play') if f.endswith(".mp3") ]
    for f in filelist:
        os.remove(os.path.join('play', f))

def play(playcount,gesture):
    class PlayThread(Thread):
        def __init__(self,playcount,gesture):
            Thread.__init__(self) 
            self.gesture = gesture
            self.playcount = playcount

        def run(self):
            t1 = gTTS(text=self.gesture, lang='en', slow=False)
            t1.save("play/"+str(self.playcount)+".mp3")
            playsound("play/"+str(self.playcount)+".mp3")
            

    newthread = PlayThread(playcount,gesture) 
    newthread.start()            

def remove_background(frame):
    fgmask = bgModel.apply(frame, learningRate=0)
    kernel = np.ones((3, 3), np.uint8)
    fgmask = cv2.erode(fgmask, kernel, iterations=1)
    res = cv2.bitwise_and(frame, frame, mask=fgmask)
    return res

def uploadDataset():
    global filename
    global labels
    labels = []
    filename = filedialog.askdirectory(initialdir=".")
    pathlabel.config(text=filename)
    text.delete('1.0', END)
    text.insert(END,filename+" loaded\n\n");


    # Get all folder names (gesture types)
    labels = [f for f in os.listdir(filename) if os.path.isdir(os.path.join(filename, f))]

    # Count total folders
    total_folders = len(labels)

    # Print results in textbox
    text.insert(END, filename + " loaded\n\n")
    text.insert(END, "Total folders present in the uploaded Dataset are : " + str(total_folders) + "\n")
    text.insert(END, "Types of hand gestures used are : " + ", ".join(labels) + "\n")
    


def trainRNN():
    global classifier
    text.delete('1.0', END)
    X_train = np.load('model/X.txt.npy')
    Y_train = np.load('model/Y.txt.npy')
    text.insert(END,"RNN is training on total images : "+str(len(X_train))+"\n")

    if os.path.exists('model/model.json'):
        with open('model/model.json', "r") as json_file:
            loaded_model_json = json_file.read()
            classifier = model_from_json(loaded_model_json)
        classifier.load_weights("model/model_weights.h5")
        classifier._make_predict_function()   
        print(classifier.summary())
        f = open('model/history.pckl', 'rb')
        data = pickle.load(f)
        f.close()
        acc = data['accuracy']
        accuracy = acc[9] * 100
        text.insert(END,"RNN Hand Gesture Training Model Prediction Accuracy = "+str(accuracy))
    else:
        classifier = Sequential()
        classifier.add(LSTM(128, return_sequences=True))
        classifier.add(Convolution2D(32, 3, 3, input_shape = (64, 64, 3), activation = 'relu'))
        classifier.add(MaxPooling2D(pool_size = (2, 2)))
        classifier.add(Convolution2D(32, 3, 3, activation = 'relu'))
        classifier.add(MaxPooling2D(pool_size = (2, 2)))
        classifier.add(Flatten())
        classifier.add(Dense(output_dim = 256, activation = 'relu'))
        classifier.add(Dense(output_dim = 5, activation = 'softmax'))
        print(classifier.summary())
        classifier.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
        hist = classifier.fit(X_train, Y_train, batch_size=16, epochs=10, shuffle=True, verbose=2)
        classifier.save_weights('model/model_weights.h5')            
        model_json = classifier.to_json()
        with open("model/model.json", "w") as json_file:
            json_file.write(model_json)
        f = open('model/history.pckl', 'wb')
        pickle.dump(hist.history, f)
        f.close()
        f = open('model/history.pckl', 'rb')
        data = pickle.load(f)
        f.close()
        acc = data['accuracy']
        accuracy = acc[9] * 100
        text.insert(END,"RNN Hand Gesture Training Model Prediction Accuracy = "+str(accuracy))

    

def run_avg(image, aWeight):
    global bg
    if bg is None:
        bg = image.copy().astype("float")
        return
    cv2.accumulateWeighted(image, bg, aWeight)

def segment(image, threshold=25):
    global bg
    diff = cv2.absdiff(bg.astype("uint8"), image)
    thresholded = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)[1]
    ( cnts, _) = cv2.findContours(thresholded.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(cnts) == 0:
        return
    else:
        segmented = max(cnts, key=cv2.contourArea)
        return (thresholded, segmented)


def webcamPredict():
    global playcount
    oldresult = 'none'
    count = 0
    fgbg2 = cv2.createBackgroundSubtractorKNN(); 
    aWeight = 0.5
    camera = cv2.VideoCapture(0)
    top, right, bottom, left = 10, 350, 325, 690
    num_frames = 0
    while(True):
        (grabbed, frame) = camera.read()
        frame = imutils.resize(frame, width=700)
        frame = cv2.flip(frame, 1)
        clone = frame.copy()
        (height, width) = frame.shape[:2]
        roi = frame[top:bottom, right:left]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (41, 41), 0)
        if num_frames < 30:
            run_avg(gray, aWeight)
        else:
            temp = gray
            hand = segment(gray)
            if hand is not None:
                (thresholded, segmented) = hand
                cv2.drawContours(clone, [segmented + (right, top)], -1, (0, 0, 255))
                roi = frame[top:bottom, right:left]
                roi = fgbg2.apply(roi); 
                cv2.imwrite("test.jpg",roi)
                img = cv2.imread("test.jpg")
                img = cv2.resize(img, (28, 28))
                img = img.reshape(1, 28, 28, 3)
                img = np.array(img, dtype='float32')
                img /= 255
                predict = classifier.predict(img)
                value = np.amax(predict)
                cl = np.argmax(predict)
                result = names[np.argmax(predict)]
                if value >= 0.99:
                    print(str(value)+" "+str(result))
                    oldresult = 'Gesture Recognize as : '+str(result)
                    cv2.putText(clone, 'Gesture Recognize as : '+str(result), (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX,0.5, (0, 255, 255), 2)
                    if oldresult != result:
                        play(playcount,result)

                        # 🔹 Show ISL image in one fixed window
                        isl_path = os.path.join("ISL", result + ".jpg")
                        if os.path.exists(isl_path):
                            isl_img = cv2.imread(isl_path)
                            isl_img = cv2.resize(isl_img, (300, 300))
                            cv2.imshow("ISL Output", isl_img)

                        # 🔹 Show ASL image in another fixed window
                        asl_path = os.path.join("ASL", result + ".jpg")
                        if os.path.exists(asl_path):
                            asl_img = cv2.imread(asl_path)
                            asl_img = cv2.resize(asl_img, (300, 300))
                            cv2.imshow("ASL Output", asl_img)

                        oldresult = result
                        playcount = playcount + 1
                cv2.imshow("video frames with only Binary Gesture Region ", roi)
            else:
                cv2.putText(clone, 'No Gesture is Shown', (10, 25),  
                            cv2.FONT_HERSHEY_SIMPLEX,0.5, (0, 255, 255), 2)
        cv2.rectangle(clone, (left, top), (right, bottom), (0,255,0), 2)
        num_frames += 1
        cv2.imshow("Video Feed", clone)
        keypress = cv2.waitKey(1) & 0xFF
        if keypress == ord("q"):
            break
    camera.release()
    cv2.destroyAllWindows()    
    

    
    
font = ('times', 16, 'bold')
#title = Label(main, text='ASL Recognition Using RNN',anchor=W, justify=CENTER)
#title.config(bg='yellow4', fg='white')  
#title.config(font=font)           
#title.config(height=3, width=120)       
#title.place(x=0,y=5)


font1 = ('times', 13, 'bold')
upload = Button(main, text="Upload ASL Dataset", command=uploadDataset)
upload.place(x=50,y=300)
upload.config(font=font1)  

pathlabel = Label(main)
pathlabel.config(bg='yellow4', fg='white')  
pathlabel.config(font=font1)           
pathlabel.place(x=50,y=350)

markovButton = Button(main, text="Train RNN with ASL Images", command=trainRNN)
markovButton.place(x=50,y=400)
markovButton.config(font=font1)

predictButton = Button(main, text="ASL Recognition from Webcam", command=webcamPredict)
predictButton.place(x=50,y=450)
predictButton.config(font=font1)


font1 = ('times', 12, 'bold')
text=Text(main,height=12,width=78)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=450,y=300)
text.config(font=font1)

deleteDirectory()
main.config(bg='magenta3')
main.mainloop()
