import glob, os
import numpy as np

#Function for checking different data for the dataset and the results of the system
def get_heading_difference(oxts_folder, smoothed_poses, accumulated_poses):
    # Geting the heading change from the OXTS data and comparing it to the heading change from the accumulated poses
    files = sorted(glob.glob(os.path.join(oxts_folder, "*.txt")))
    oxts = np.array([np.loadtxt(f) for f in files])
    yaw = np.unwrap(oxts[:, 5])
    total_heading_change_oxts = np.degrees(yaw[-1] - yaw[0])

    # Getting the heading change from the accumulated poses
    # Asked an AI agent to help with the math for these
    R_first = accumulated_poses[0][:3, :3]
    R_last = accumulated_poses[-1][:3, :3]
    heading_first = np.arctan2(-R_first[0, 2], R_first[2, 2])
    heading_last = np.arctan2(-R_last[0, 2], R_last[2, 2])
    change_in_heading = float(np.degrees(heading_last - heading_first))

    # Getting the difference in positions since the change in the image was small along with change in the smoothness of the trajectory
    non_kf_positions = np.array([T[:3, 3] for T in accumulated_poses])
    kf_positions = np.array([T[:3, 3] for T in smoothed_poses])
    gap = np.linalg.norm(non_kf_positions - kf_positions, axis=1)
    non_kf_path = np.linalg.norm(np.diff(non_kf_positions, n=2, axis=0), axis=1).mean()
    kf_path = np.linalg.norm(np.diff(kf_positions, n=2, axis=0), axis=1).mean()

    # print("OXTS heading change in degrees left:", total_heading_change_oxts)
    # print("Accumulated poses heading change in degrees left:", change_in_heading)
    # print("Max gap in positions:", gap.max())
    # print("Mean smoothness in non-KF positions:", non_kf_path)
    # print("Mean smoothness in KF positions:", kf_path)
    return
