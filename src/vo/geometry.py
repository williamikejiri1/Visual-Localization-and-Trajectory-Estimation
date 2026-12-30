# Need to compute relative pose per each frame pair
# Then accumulate the poses by converting them into global poses and then chaining
# Check how to keep them in a homogeneous matrix, obeys SE(3)
# NEed to get their R and t between the frame matches

import numpy as np
import cv2, glob

# Function to estimate the relative pose
# Need to get it for each frame pair
def calculate_r_t_per_pair(keypoints_list, matches, intrinsic_matrix):

    motion_between_frames = []
    inliners_count_list = []

    for i, point_matches in enumerate(matches):

        # If there are not enough matches, just return identity matrix and 0 inliers
        if len(point_matches) < 8:
            motion_between_frames.append(np.eye(4))
            inliners_count_list.append(0)
            continue

        # Getting points for each frame and casting them to float32 to use in findEssentialMat and recoverPose
        points_1 = np.float32([keypoints_list[i][m.queryIdx].pt for m in point_matches])
        points_2 = np.float32([keypoints_list[i + 1][m.trainIdx].pt for m in point_matches])

        # Could not simply remove image since the duplicated image is to be used in conjusnction with image_03 for stereo matching
        # The 5 lines below were generated with the help from AI, they handle the case with duplicate images in the KITTI dataset and when the motion is too small
        # Idea comes from parallax gating, which is used to filter out points that have little to no motion between frames
        pixel_motion = np.median(np.linalg.norm(points_2 - points_1, axis=1))
        if pixel_motion < 0.5:
            motion_between_frames.append(np.eye(4))
            inliners_count_list.append(0)
            continue
        
        # Getting essential matrix with RANSAC using findEssentialMat
        essential_matrx, mask = cv2.findEssentialMat(points_1, points_2, intrinsic_matrix, method=cv2.RANSAC, prob=0.999, threshold=1.0)
        # x is points to the right, y is points down, z is points forward

        # Get the pose
        inliers_count, R, t, mask = cv2.recoverPose(essential_matrx, points_1, points_2, intrinsic_matrix, mask=mask)
        inliners_count_list.append(inliers_count)

        # Turn it into a homogeneous matrix to do pose accumulation
        # This way it also keeps the poses in SE(3)
        flat_translation = t.ravel()
        homogeneous = np.eye(4)
        homogeneous[:3, :3] = R
        homogeneous[:3, 3] = flat_translation

        motion_between_frames.append(homogeneous)

    return motion_between_frames, inliners_count_list

# Pose accumulation through chaining, similar to lab 3
# Function for pose accumulation using chaining where pose T0 is the start
def pose_accumulation(per_pair_R_t):
    # Create initial identity matrix
    current_pose = np.eye(4)
    # Get poses and iterate, to get global poses
    # keep it in a homogeneous matrix, check if it obeys SE(3)
    accumulated_poses = [np.eye(4)]
    # Loop checked by AI
    for i in per_pair_R_t:
        # Camera to wolrd coordinates
        # Need to use right multiplication for the chaining
        current_pose = current_pose @ np.linalg.inv(i)
        accumulated_poses.append(current_pose)
    return accumulated_poses

# Need to get the positions of the camera from the accumulated poses
# 4x4 homogeneous matrix, last column has the camera location
def get_camera_positions(accumulated_poses):
    camera_positions = np.array([each_pose[:3, 3] for each_pose in accumulated_poses])
    return camera_positions