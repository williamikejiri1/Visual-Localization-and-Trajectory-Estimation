# Final Project Autonomous Driving
# Fall 2026 - Texas Tech University
# William Ikejiri

import cv2, glob, os
import numpy as np

# Loading frames from KITTI dataset, taken from lab 4
# Arrays for one the image folders and for the grayscale images
def load_images(images_folder):
    images = []
    grayscale_images = []
    # path_images = "/home/william/Documents/Autonomous Driving Fall 2026/2011_09_26_drive_0002_sync/2011_09_26/2011_09_26_drive_0002_sync/image_02/data/*.png"
    # Loading images from the path above
    for img in sorted(glob.glob(os.path.join(images_folder, "*.png"))):
        n = cv2.imread(img)
        images.append(n)

    for i,j in enumerate(images):
        grayscale = cv2.cvtColor(j, cv2.COLOR_BGR2GRAY)
        grayscale_images.append(grayscale)
        # print("Read images successfully") # for checking if they were written succesfully

    return grayscale_images

# Function for loading in calibrations
def load_KITTI_calibration(path):
    # Declaring path to camera calibration
    # path_calibration = "/home/william/Documents/Autonomous Driving Fall 2026/2011_09_26_drive_0002_sync/2011_09_26_calib/2011_09_26/calib_cam_to_cam.txt"
    path_calibration = path
    calibration = {}
    with open(path_calibration) as f:
        # Going through each line and parsing the calibration keys and values
        for i in f:
            i = i.strip()
            key, value = i.split(":",1)
            # TO ignore the date
            if key == "calib_time":
                continue 
            calibration[key] = np.array([float(x) for x in value.split()])
    return calibration