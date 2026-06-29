import numpy as np
def calculate_brightness(img):
    if len(img)==0 :
        return -1
    bright=0
    for i in range(len(img)):
        if len(img[i])!=len(img):
            return -1
        for j in range(len(img[0])):
            if  (img[i][j]<0 or img[i][j]>255):
                return -1
            bright=bright+img[i][j]
            
    return np.round(bright/(len(img)*len(img[0])),2)

