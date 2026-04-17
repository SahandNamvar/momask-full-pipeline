from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

REPO_ROOT = Path(__file__).resolve().parent

KINEMATIC_TREE = [
    [0, 2, 5, 8, 11],
    [0, 1, 4, 7, 10],
    [0, 3, 6, 9, 12, 15],
    [9, 14, 17, 19, 21],
    [9, 13, 16, 18, 20],
]

def export_clean_motion_mp4(
    npy_path,
    output_path,
    fps=20,
    figsize=(5, 5),
    elev=120,
    azim=-90,
    linewidth=3,
    joint_size=0,
    pad=0.15,
):
    npy_path = Path(npy_path)
    output_path = Path(output_path)

    data = np.load(npy_path)
    print("Loaded:", npy_path)
    print("Shape:", data.shape)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    mins = data.min(axis=(0, 1))
    maxs = data.max(axis=(0, 1))

    ranges = maxs - mins
    mins = mins - pad * ranges
    maxs = maxs + pad * ranges

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    def _set_clean_axes():
        ax.set_xlim(mins[0], maxs[0])
        ax.set_ylim(mins[1], maxs[1])
        ax.set_zlim(mins[2], maxs[2])
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()

        try:
            ax.set_box_aspect((
                maxs[0] - mins[0],
                maxs[1] - mins[1],
                maxs[2] - mins[2],
            ))
        except Exception:
            pass

    def draw_frame(i):
        ax.cla()
        pts = data[i]

        for chain in KINEMATIC_TREE:
            chain = np.array(chain)
            ax.plot(
                pts[chain, 0],
                pts[chain, 1],
                pts[chain, 2],
                linewidth=linewidth
            )

        if joint_size and joint_size > 0:
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=joint_size)

        _set_clean_axes()

    ani = FuncAnimation(fig, draw_frame, frames=len(data), interval=1000 / fps)

    try:
        ani.save(str(output_path), writer="ffmpeg", fps=fps, dpi=150)
    finally:
        plt.close(fig)

    print("Saved:", output_path)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python export_clean_video.py <input_npy> <output_mp4>")

    input_npy = Path(sys.argv[1])
    output_mp4 = Path(sys.argv[2])
    export_clean_motion_mp4(input_npy, output_mp4)
