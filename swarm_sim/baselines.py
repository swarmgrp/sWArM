"""Kinematic forecasters (same as CoWAM): constant twist and chunk rollout, world frame, 15 Hz."""
import numpy as np

DT = 1.0 / 15


def rollout_chunk(pose, chunk, H):
    """Integrate body twists chunk [L, 3] (L >= max H) from pose [3]; xy after each h in H -> [|H|, 2]."""
    chunk = np.asarray(chunk, np.float64)
    yaw = pose[2] + np.cumsum(chunk[:, 2]) * DT
    yaw0 = np.concatenate([[pose[2]], yaw[:-1]])
    c, s = np.cos(yaw0), np.sin(yaw0)
    x = pose[0] + np.cumsum((c * chunk[:, 0] - s * chunk[:, 1]) * DT)
    y = pose[1] + np.cumsum((s * chunk[:, 0] + c * chunk[:, 1]) * DT)
    idx = np.minimum(np.array(H) - 1, len(chunk) - 1)
    return np.stack([x[idx], y[idx]], -1)


def rollout_twist(pose, twist, H):
    return rollout_chunk(pose, np.repeat(np.asarray(twist, np.float64)[None], max(H), 0), H)
