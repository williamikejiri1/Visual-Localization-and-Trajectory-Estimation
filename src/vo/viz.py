import yaml
import matplotlib.pyplot as plt
import numpy as np

def plot_trajectory_xz(positions, plot_path, smoothed_positions):
    plt.figure(figsize=(10, 10))
    plt.plot(smoothed_positions[:, 0], smoothed_positions[:, 2], "-", label="With KF smoothing")
    plt.plot(positions[:, 0], positions[:, 2], "--", label="Without KF smoothing")
    plt.plot(positions[0, 0], positions[0, 2], "o", color="black", label="Start")
    end = smoothed_positions[-1]
    plt.plot(end[0], end[2], "o", color="blue", label="End")
    plt.xlabel("x axis")
    plt.ylabel("z axis")
    plt.title("Trajectory plotting Final Project xz view")
    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()

def plot_trajectory_3d(positions, plot_path, smoothed_positions):
    fig = plt.figure(figsize=(10, 10))
    plt2 = fig.add_subplot(projection="3d")
    plt2.plot(smoothed_positions[:, 0], smoothed_positions[:, 2], -smoothed_positions[:, 1], "-", color="red", label=" With Kalman smoothing")
    plt2.plot(positions[:, 0], positions[:, 2], -positions[:, 1], "--", label="Without KF smoothing")
    plt2.scatter(positions[0, 0], positions[0, 2], -positions[0, 1], color="black", marker="o", label="Start")
    end = smoothed_positions[-1]
    plt2.scatter(end[0], end[2], -end[1], color="blue", marker="o", label="End")
    plotted = np.c_[positions[:, 0], positions[:, 2], -positions[:, 1]]
    center = (plotted.max(axis=0) + plotted.min(axis=0)) / 2
    half_range = (plotted.max(axis=0) - plotted.min(axis=0)).max() / 2
    plt2.set_xlim(center[0] - half_range, center[0] + half_range)
    plt2.set_ylim(center[1] - half_range, center[1] + half_range)
    plt2.set_zlim(center[2] - half_range, center[2] + half_range)
    plt2.set_box_aspect((1, 1, 1))
    plt2.set_xlabel("x")
    plt2.set_ylabel("z")
    plt2.set_zlabel("-y")
    plt2.set_title("Trajectory plotting Final Project 3D view")
    plt2.view_init(elev=25, azim=-60)
    plt2.legend()
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()