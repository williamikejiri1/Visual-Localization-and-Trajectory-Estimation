import numpy as np

# Imported mainly from Lab 1 part 2 but modified to work with the 3D space and to perform smoothing
class KalmanFilter:
    def __init__(self, F, B, H, Q, initial_state, initial_P):
        # H and F now needs to handle the 3D nature of the motion
        self.F = F # Used to be A, state transition matrix containing position and velocity
                # F gets multiplied by the actual current state matrix [px,py,pz,vx,vy,vz] which produces the new state
                # 6x6 dimension
        self.B = B # How the input affects the system, 6x3 dimensions
        self.H = H #H is the velocity reading, 3x6 for the velocity in 3D space, used to be C
        self.Q = Q # covariance
        self.x = initial_state
        self.P = initial_P
        # Using numpy to initialize a 6x6 matrix, needed to adapt dimensions
        self.I = np.eye(6)

    def predict(self):
        # Following operations from slides using dot product and transpose functions
        # xk- = F * x(k-1) + B * input u
        # self.P = A * P * A(transpose) + self.Q

        # self.x is the car's state [px,py,pz,vx,vy,vz]
        # TO predict new state we need to apply the transition matrix to the current state and add the other forces such as acceleration
        # Removed u since it's not used/known
        self.x = np.dot(self.F, self.x)

        # Need to also update the covariance and use .T to transpose the matrix to ensure it's in the correct shape
        self.P = np.dot(np.dot(self.F, self.P), self.F.T) + self.Q

        return self.x

    def update(self, z, R):
        # z is sensor data with R
        # might need speed_predict
        # y = yk - H * xk-, need to find error by subtracting predicted position in self.x from sensor data z. Need to multiply by H to make matrices compatible and only have position
        # S = self.H * self.P * self.H + R
        # Kalman Gain = self.P * self.H * S ** (-1)
        # speed_fused = x + K*y
        # self.P = self.P * I-(K * self.H)

        # Calculating error between prediction and hardware data
        y = z - np.dot(self.H, self.x)

        # Getting Kalman Gain
        S = np.dot(np.dot(self.H, self.P), self.H.T) + R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))

        # Update car's state prediction and update the covariance again
        self.x = self.x + np.dot(K, y)
        self.P = np.dot((self.I - np.dot(K, self.H)), self.P)

        return self.x

# ====================================================
# Adding the applyKF function to smooth the trajectory and poses

# Commeting to work on later submission for the adaptive R
# def calculate_adaptive_measurement_noise(inliers_count_list, k):
#     r_min=0.05 
#     r_max=1.0 
#     alpha=0.3
#     window=20
#     n_min=10
#     start = max(0, k - window + 1)
#     rolling_avg = float(np.mean(inliers_count_list[start : k + 1]))
#     effective_inliers = max(float(inliers_count_list[k]), float(n_min))
#     u_k = rolling_avg / effective_inliers
#     r_adaptive = r_min + (r_max - r_min) * (1.0 - np.exp(-alpha * u_k))
#     R_k = np.eye(3) * (r_adaptive ** 2)
#     return R_k, r_adaptive

def applyKF(accumulated_poses, process_noise, measurement_noise, inliers_count_list):
    # Applying the KF to the resulting tranjectory and poses
    # No GPS measurement compared to lab 1 so need to use the difference between each step to get the velocity between frames and use that as the measurement for the KF
    # Need to take in the accumulated chained poses and the differences between them to use as sensor inputs 
    # Using the main run sequence structure from lab 1
 
    # dt set to 1 to reference the frames
    dt = 1.0
    
    # F now is now 6x6
    F = np.eye(6)
    F[:3, 3:] = dt * np.eye(3)
 
    # B from lab 1 but using 3D space
    # no input in this case so deleted u
    B = np.array([
        [0.5 * dt ** 2, 0, 0],
        [0, 0.5 * dt ** 2, 0],
        [0, 0, 0.5 * dt ** 2],
        [dt, 0, 0],
        [0, dt, 0],
        [0, 0, dt]
    ])
 
    # Using H with velocity, used AI to get more information on NumPy functions such as hstack and vstack to stack matrices
    H = np.hstack([np.zeros((3, 3)), np.eye(3)])
 
    # Similar Q and R from Lab 1 with fixed process and measurement noise but now in 3D space
    Q = np.eye(6) * process_noise
    R = np.eye(3) * measurement_noise
 
    # Getting the camera positions from the accumulated poses which is the measurement for the KF
    camera_positions = np.array([pose[:3, 3] for pose in accumulated_poses])
    # Getting the difference between each step to use as the velocity between frames for the KF
    diff_between_steps = np.diff(camera_positions, axis=0)
    initial_diff = diff_between_steps[0].reshape(3, 1)
    initial_camera = camera_positions[0].reshape(3, 1)
 
    # Mirroring main loop from Lab 1 and the KF steps to adjust the measurements for each frame
    # Setting position to 0
    kf_x0 = np.vstack([initial_camera, initial_diff])
    # Setting position to 0 and velocity to 1
    kf_P0 = np.diag([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    kf = KalmanFilter(F, B, H, Q, kf_x0, kf_P0)
    # Running KF on the first step to initialize
    kf.update(initial_diff, R) 

    # Get the camera positions and apply the Kalman Filter to smooth the trajectory
    smoothed_positions = [camera_positions[0].copy()]
    for i in range(1, len(camera_positions)):
        # Calling predict step to predict new state and update covariance
        est_state = kf.predict()
        # Using len(camera_positions)-1 to avoid index out of bounds error since diff_between_steps is one less than the number of camera positions
        if i < (len(camera_positions)-1):
            # Reshaping the measurement of step delta to be compatible with the KF update step
            measurement = diff_between_steps[i].reshape(3, 1)
            # Update state prediction and covariance again
            # R, _ = calculate_adaptive_measurement_noise(inliers_count_list, i)
            est_state = kf.update(measurement, R)
        # Separate out the new smoothed positions and append
        smoothed_positions.append(est_state[:3, 0].copy())
    smoothed_positions = np.array(smoothed_positions)
 
    # Replacing the the translation in the accumulated poses with the smoothed positions from the KF
    smoothed_poses = []
    for pose, position in zip(accumulated_poses, smoothed_positions):
        new_pose = pose.copy()
        new_pose[:3, 3] = position
        smoothed_poses.append(new_pose)
 
    return smoothed_poses, smoothed_positions