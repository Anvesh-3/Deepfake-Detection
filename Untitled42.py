#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
import cv2
import pandas as pd
import glob
import os, fnmatch
from pathlib import Path
from mtcnn import MTCNN

print("All imports successful ✅")


# In[4]:


def extract_multiple_videos(input_filename, image_path_infile):
    """
    Extract video file into sequence of images.
    """

    i = 1  # Counter for frames

    cap = cv2.VideoCapture(input_filename)

    if not cap.isOpened():
        print("Error opening video file")
        return

    while True:
        ret, frame = cap.read()  # Read frame

        if ret:
            cv2.imwrite(
                os.path.join(image_path_infile, f"{i}.jpg"),
                frame
            )
            i += 1
        else:
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"Extraction completed. {i-1} frames saved.")


# In[5]:


video_path = r"C:\Users\EJ562WS\Downloads\Code video.mp4"
output_folder = r"C:\Users\EJ562WS\Downloads\frames"

os.makedirs(output_folder, exist_ok=True)

extract_multiple_videos(video_path, output_folder)


# In[6]:


import os

print("Current working directory:", os.getcwd())
print("Video exists:", os.path.exists("sample_video.mp4"))


# In[7]:


extract_multiple_videos(fake_video_name, fake_image_path_for_frame)
extract_multiple_videos(real_video_name, real_image_path_for_frame)


# In[8]:


fake_video_name = r"C:\Users\EJ562WS\Videos\fake_video.mp4"
real_video_name = r"C:\Users\EJ562WS\Videos\real_video.mp4"

fake_image_path_for_frame = r"C:\Users\EJ562WS\frames\fake"
real_image_path_for_frame = r"C:\Users\EJ562WS\frames\real"

os.makedirs(fake_image_path_for_frame, exist_ok=True)
os.makedirs(real_image_path_for_frame, exist_ok=True)

extract_multiple_videos(fake_video_name, fake_image_path_for_frame)
extract_multiple_videos(real_video_name, real_image_path_for_frame)


# In[1]:


from skimage import measure
def mse(imageA, imageB):
    # the 'Mean Squared Error' between the two images is the
    # sum of the squared difference between the two images;
    # NOTE: the two images must have the same dimension
    err = np.sum((imageA.astype("float") - imageB.astype("float")) ** 2)
    err /= float(imageA.shape[0] * imageA.shape[1])
# return the MSE, the lower the error, the more "similar"
    # the two images are
    return err
def compare_images(imageA, imageB, title):
    # compute the mean squared error and structural similarity
    # index for the images
    m = mse(imageA, imageB)
    s = measure.compare_ssim(imageA, imageB)
    # setup the figure
    fig = plt.figure(title)
    plt.suptitle("MSE: %.2f, SSIM: %.2f" % (m, s))
    # show first image
    ax = fig.add_subplot(1, 2, 1)
    plt.imshow(imageA, cmap = plt.cm.gray)
    plt.axis("off")
    # show the second image
    ax = fig.add_subplot(1, 2, 2)
    plt.imshow(imageB, cmap = plt.cm.gray)
    plt.axis("off")
    # show the images
    plt.show()


# In[2]:


import sys
get_ipython().system('{sys.executable} -m pip install scikit-image')


# In[1]:


from skimage.metrics import structural_similarity as ssim


# In[2]:


import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim

def mse(imageA, imageB):
    # Mean Squared Error
    err = np.sum((imageA.astype("float") - imageB.astype("float")) ** 2)
    err /= float(imageA.shape[0] * imageA.shape[1])
    return err

def compare_images(imageA, imageB, title):
    # compute MSE and SSIM
    m = mse(imageA, imageB)
    s = ssim(imageA, imageB)

    # setup the figure
    fig = plt.figure(title)
    plt.suptitle(f"MSE: {m:.2f}, SSIM: {s:.2f}")

    # show first image
    ax = fig.add_subplot(1, 2, 1)
    plt.imshow(imageA, cmap="gray")
    plt.axis("off")

    # show second image
    ax = fig.add_subplot(1, 2, 2)
    plt.imshow(imageB, cmap="gray")
    plt.axis("off")

    plt.show()


# In[ ]:




