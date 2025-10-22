import os

import cv2
import numpy as np


cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

imgBackground = cv2.imread('Ressources/background.png')


folderModePath = "Ressources/Modes"
modePath = os.listdir(folderModePath)
imgModeList = []
for path in modePath:
    imgModeList.append(cv2.imread(os.path.join(folderModePath, path)))
    # print(len(imgModeList))



while True:
    success, img = cap.read()
    imgBackground[162:162 + 480, 55:55 + 640] = img
    imgBackground[44:44 + 633, 808:808 + 414] = imgModeList[3]

    #cv2.imshow('Camera visio surveillance', img)
    cv2.imshow('Background image', imgBackground)
    cv2.waitKey(1)