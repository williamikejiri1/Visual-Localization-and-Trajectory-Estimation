import argparse, yaml, cv2
import numpy as np
from vo.io_kitti import load_images, load_KITTI_calibration
from vo.camera import separate_camera_intrinsic_matx
from vo.feature import get_ORB_keypoints_and_match
from vo.geometry import calculate_r_t_per_pair, pose_accumulation, get_camera_positions
from vo.viz import plot_trajectory_xz, plot_trajectory_3d
from vo.smoothing import KalmanFilter, applyKF
from vo.checks import get_heading_difference

#Main function to run the lab
def main():
    # Parses the inputs, configs are located in the YAML file
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        #Loading the yaml configs
        yaml_config = yaml.safe_load(f)

    # Calling the necessary functions in order, pulling configs from yaml file

    # Reading in the files and parameters ================================
    images = load_images(yaml_config["images_folder"])
    calibration = load_KITTI_calibration(yaml_config["camera_calibration_file"])
    # K is just the camera parameters, extracted from the whole calib file
    K = separate_camera_intrinsic_matx(calibration)

    # Extracting features and matching ================================   
    # Getting keypoints and the matches between frame pairs 
    total_keypoints, total_matches = get_ORB_keypoints_and_match(images)

    # Calling pose accumulation functions ================================ 
    per_pair_R_t, inliers_count = calculate_r_t_per_pair(total_keypoints, total_matches, K)
    accumulated_poses = pose_accumulation(per_pair_R_t)

    # For getting the camera positions need to take the last column of each pose matrix ==================================
    camera_positions_to_world = get_camera_positions(accumulated_poses)

    # Implementing smoothing using Kalman Filtering ===========================
    smoothed_poses, smoothed_positions = applyKF(accumulated_poses, yaml_config["process_noise"], yaml_config["measurement_noise"], inliers_count)

    # Saving the estimated and smoothed trajectories to text files
    # Export them in the same fashion as KITTI, with each row being a flattened 3x4 matrix
    np.savetxt(yaml_config["traj_est_path"], [pose[:3, :].ravel() for pose in accumulated_poses])
    np.savetxt(yaml_config["traj_smooth_path"], [pose[:3, :].ravel() for pose in smoothed_poses])

    # Trajectory plotting, using xz
    # Added the plot path to the yaml file
    plot_trajectory_xz(camera_positions_to_world, yaml_config["plot_path"], smoothed_positions)
    # Trajectory plotting, using 3D
    plot_trajectory_3d(camera_positions_to_world, yaml_config["plot_path_3d"], smoothed_positions)

    # Getting different stats to compare results
    get_heading_difference(yaml_config["oxts_folder"], smoothed_poses, accumulated_poses)

if __name__ == "__main__":
    main()