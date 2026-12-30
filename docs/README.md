KITTI dataset used: Raw data, City, 2011_09_26_drive_0014 (1.2 GB) synced+ rectified
Calibration file: calib_cam_to_cam.txt

To run and install the depenedencies in the venv:

1. python -m venv venv
2. source venv/bin/activate
3. pip install -e .
4. Change configuration in configs/final_project.yaml to adjust the file paths
5. Run program, sample run command from terminal:
    
    python3 scripts/run_kitti.py --config configs/final_project.yaml


Project structure:
run_kitti.py -> Main script for running the lab
io_kitti.py -> Loads inputs
camera.py -> Gets camera instrinsic parameters K from calibration file
smoothing.py -> Added the kalman Filter for smoothing
feature.py -> Gets ORB keypoints and does matching using BFMatcher
geometry.py -> Gets R,t for frame pairs, calculates accumulated poses, and gets camera position from 4x4 matrix.
viz.py -> Plotting trajectory
checks.py -> Extract the heading change from the poses to compare against the oxts along with getting other metrics for the report.


Different references used, either for understanding what the code structure should be and how functions should be implemented or to have a better understanding behind the theory of what's being applied and how it related to class:
https://medium.com/@rushideshmukh23/visual-odometry-a-practical-guide-71ddff1687cd
https://github.com/kuangliu/kitti-utils/blob/master/calibration.py
https://github.com/alexstaravoitau/KITTI-Dataset/blob/master/kitti-dataset.ipynb
https://stackoverflow.com/questions/29407474/how-to-understand-the-kitti-camera-calibration-files
https://packaging.python.org/en/latest/guides/writing-pyproject-toml/
https://wbarillon.medium.com/why-i-started-using-pyproject-toml-in-all-my-python-projects-3dc0d761c747
https://www.geeksforgeeks.org/machine-learning/python-opencv-flannbasedmatcher-function/
https://amroamroamro.github.io/mexopencv/matlab/cv.findEssentialMat.html
https://amroamroamro.github.io/mexopencv/matlab/cv.recoverPose.html
https://stackoverflow.com/questions/77522308/understanding-cv2-recoverposes-coordinate-frame-transformations
https://www.thinkautonomous.ai/blog/ransac-algorithm/
https://docs.opencv.org/4.13.0/dc/dc3/tutorial_py_matcher.html
http://stereo--vision.com/kiji12e.html
https://medium.com/@nasuhcanturker/depth-perception-with-stereo-cameras-epipolar-geometry-and-disparity-map-675b86c0298b
https://github.com/abderrahmanefrt/3D-Reconstruction-from-Stereo-Images-using-Computer-Vision/blob/main/main.py
https://towardsdatascience.com/master-the-3d-reconstruction-process-step-by-step-guide/

For final: ==========================================
https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/13-Smoothing.ipynb
https://pyquantlab.com/article.php?file=Adaptive%20Kalman%20Filter%20Trading%20Strategy%20with%20Python%20Implementation%2C%20Optimization%2C%20and%20Rolling%20Backtest.html
https://pyquantlab.medium.com/adapting-to-market-noise-a-kalman-filter-strategy-with-dynamic-noise-parameters-b64cf9a048f2
https://stackoverflow.com/questions/75926943/how-to-create-kalman-filter-for-3d-object-tracking
https://www.einfochips.com/blog/understanding-adaptive-kalman-filters-in-digital-signal-processing/
https://www.geeksforgeeks.org/python/three-dimensional-plotting-in-python-using-matplotlib/
https://arxiv.org/pdf/1702.00884
https://arxiv.org/pdf/1502.00956


AI use disclaimer: ====================================
- Asked what the main variables in a Kalman Filter would represent when accounting for a 3D model.
- Used to check available NumPy functions to perform desired matrix operations needed for the Kalman Filter inputs such as hstack and vstack in applyKF().
- Used to find a new solution to an issue where there was a duplicate image in the KITTI dataset, causing there to not be enough motion to compute the motion using cv2.findEssentialMat().
- Used it to understand how to interpret the oxts file to obtain heading change to compare against the trajectory obtained along with how to get the change from the accumulated poses. Also with how to perform some of the comparisons.
- Used to get help with translating the equations in the slides into LaTex to be inserted into the final report.
- Used it to understand the implementation on this repo and how I could use Kalman Filters in this application:
https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python/blob/master/13-Smoothing.ipynb
