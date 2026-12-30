# Function to get only the camera 02 data
def separate_camera_intrinsic_matx(calibration):
    # Need to read in K which is 3x3 matrix from P_rect_02
    # Only use the 3x3 data from the 3x4 matrix since we're using rectified
    reshaped = calibration[f"P_rect_02"].reshape(3, 4)
    return reshaped[:, :3]