import os
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def load_aligned_keypoints(npz_path, min_vis=0.5, max_fill_sec=0.5):
    """
    Load raw data on the video timeline (T,33,3), its visibility (T,33) and fps.
    Frames without a pose or with mean visibility < min_vis are nan.
    Nan runs up to max_fill_sec are filled linearly, longer runs stay nan.
    """
    npz = np.load(npz_path, allow_pickle=True)
    data, fps = npz["data"], float(npz["fps"])
    data = data[np.lexsort((data[:, 1].astype(int), data[:, 0].astype(int)))]  # by frame, then landmark

    frames = data[::33, 0].astype(int)
    seq = np.full((frames.max() + 1, 33, 3), np.nan)
    seq[frames] = data[:, 2:5].astype(float).reshape(-1, 33, 3)
    vis = np.full((len(seq), 33), np.nan)
    vis[frames] = data[:, 5].astype(float).reshape(-1, 33)

    # close-up or person out of the picture: the model still returns a body, with low visibility
    seq[vis.mean(axis=1) < min_vis] = np.nan

    # fill short nan runs between two valid frames
    bad = np.flatnonzero(np.isnan(seq[:, 0, 0]))
    for run in np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1) if len(bad) else []:
        a, b = run[0] - 1, run[-1] + 1
        if a >= 0 and b < len(seq) and len(run) <= max_fill_sec * fps:
            w = ((run - a) / (b - a))[:, None, None]
            seq[run] = (1 - w) * seq[a] + w * seq[b]
            vis[run] = (1 - w[:, :, 0]) * vis[a] + w[:, :, 0] * vis[b]

    return seq, vis, fps


def valid_segments(seq):
    """(start, end) of the frame runs without nan"""
    valid = np.r_[0, ~np.isnan(seq[:, 0, 0]), 0].astype(int)
    edges = np.flatnonzero(np.diff(valid))
    return list(zip(edges[::2], edges[1::2]))


def smooth_sequence(seq, fps, window_sec=0.2, polyorder=2):
    """
    seq: (T,33,3) on the video timeline
    Return savitzky-golay smoothed (T,33,3), each valid segment on its own
    """
    out = seq.copy()
    window = int(round(window_sec * fps)) // 2 * 2 + 1  # odd number of frames
    for a, b in valid_segments(seq):
        if b - a > window:  # a segment shorter than the window stays as it is
            out[a:b] = savgol_filter(seq[a:b], window, polyorder, axis=0)
    return out


def create_visible_foot_target(seq, vis, min_vis=0.5, all_feet=True):
    """
    seq: (T,33,3) on the video timeline, vis: (T,33)
    Return target grounded by the foot joints in frames where a foot is visible, no clamp (T,33,3)
    """
    # visibility only says whether the feet are in the picture: a foot hidden behind the other leg
    # still stands on the floor, so all foot joints (27~32) count once one of them is visible
    seen = (vis[:, 27:33] >= min_vis).any(axis=1)
    ground = np.where(seen, seq[:, 27:33, 1].min(axis=1), np.nan)
    if not all_feet:  # first try: only the visible foot joints (fails for a foot hidden behind the other leg)
        feet = np.where(vis[:, 27:33] >= min_vis, seq[:, 27:33, 1], np.inf).min(axis=1)
        ground = np.where(np.isinf(feet), np.nan, feet)

    for a, b in valid_segments(seq):
        t, g = np.arange(a, b), ground[a:b]
        ok = ~np.isnan(g)
        if ok.any():
            # no visible foot in a frame: floor from the nearest frames that see one
            ground[a:b] = np.interp(t, t[ok], g[ok])
        else:
            # no foot seen in the whole segment (upper body only): one constant floor, adds no noise
            ground[a:b] = np.median(seq[a:b, 27:33, 1].min(axis=1))

    out = seq.copy()
    out[:, :, 1] -= ground[:, None]
    return out


def load_image_keypoints(npz_path, n_frames):
    """2d position in the picture (T,33,2), 0~1 with y down, on the video timeline"""
    npz = np.load(npz_path, allow_pickle=True)
    data, image = npz["data"], npz["image"]
    order = np.lexsort((data[:, 1].astype(int), data[:, 0].astype(int)))
    img = np.full((n_frames, 33, 2), np.nan)
    img[data[order][::33, 0].astype(int)] = image[order].reshape(-1, 33, 2)
    return img


def foot_contact(img, vis, fps, min_vis=0.5, near=0.15, still=0.5):
    """
    img: (T,33,2), vis: (T,33)
    Return (T,2) bool, left / right foot standing on the floor:
    in the picture the foot is near the floor line and does not move (fixed camera)
    """
    # leg length in the picture (hip to ankle) is the scale of both thresholds
    leg = np.nanmedian(np.linalg.norm(img[:, [23, 24]] - img[:, [27, 28]], axis=2))
    k = max(1, int(round(0.05 * fps)))  # speed over +-0.05 s
    contact = np.zeros((len(img), 2), bool)
    for side, foot in enumerate(([27, 29, 31], [28, 30, 32])):
        low = img[:, foot, 1].max(axis=1)  # lowest point of the foot in the picture
        floor_line = np.nanpercentile(low, 90)  # feet are on the floor most of the time
        pos = img[:, foot].mean(axis=1)
        speed = np.full(len(img), np.nan)
        speed[k:-k] = np.linalg.norm(pos[2 * k:] - pos[:-2 * k], axis=1) / (2 * k) * fps
        with np.errstate(invalid="ignore"):
            contact[:, side] = ((low > floor_line - near * leg) & (speed < still * leg)
                                & (vis[:, foot].max(axis=1) >= min_vis))
    return contact


def create_contact_floor_target(seq, vis, img, fps, min_contact=0.5, floor_down=True):
    """
    seq: (T,33,3) on the video timeline, vis: (T,33), img: (T,33,2)
    Return target grounded only by the feet that stand on the floor, no clamp (T,33,3).
    With no foot on the floor (feet lifted while sitting, jump) the floor is kept from the frames around.
    A segment where contact is found in fewer than min_contact of the frames uses the visible-foot floor.
    """
    contact = foot_contact(img, vis, fps)
    left = np.where(contact[:, 0], seq[:, [27, 29, 31], 1].min(axis=1), np.nan)
    right = np.where(contact[:, 1], seq[:, [28, 30, 32], 1].min(axis=1), np.nan)
    ground = np.fmin(left, right)  # fmin ignores nan

    visible_floor = seq[:, 1, 1] - create_visible_foot_target(seq, vis)[:, 1, 1]
    for a, b in valid_segments(seq):
        t, g = np.arange(a, b), ground[a:b]
        ok = ~np.isnan(g)
        if ok.any() and ok.mean() >= min_contact:
            ground[a:b] = np.interp(t, t[ok], g[ok])
        else:
            # contact is not found often enough to trust it (feet always moving, feet hidden)
            ground[a:b] = visible_floor[a:b]

    # a visible foot below that floor is standing on it: the floor goes down to it, never up to a lifted foot
    if floor_down:
        seen = (vis[:, 27:33] >= 0.5).any(axis=1)
        ground = np.fmin(ground, np.where(seen, seq[:, 27:33, 1].min(axis=1), np.nan))

    out = seq.copy()
    out[:, :, 1] -= ground[:, None]
    return out


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

        # ------------------------------------------------------------
        # 3) On the video timeline, low-confidence frames removed (S1)
        # ------------------------------------------------------------
        aligned_seq, vis, fps = load_aligned_keypoints(path)
        np.save(os.path.join(OUT_DIR, f"{base}_aligned.npy"), aligned_seq)
        print(f"Saved aligned → {base}_aligned.npy, valid segments {valid_segments(aligned_seq)}")

        # ------------------------------------------
        # 4) Floor from the visible foot joints (S2)
        # ------------------------------------------
        grounded_seq = create_visible_foot_target(aligned_seq, vis)
        np.save(os.path.join(OUT_DIR, f"{base}_grounded.npy"), grounded_seq)

        # ---------------------------------------------------------------------------
        # 5) Smoothed (S3), then the floor from the feet standing on it (S4): final
        # ---------------------------------------------------------------------------
        image_seq = load_image_keypoints(path, len(aligned_seq))
        refined_seq = create_contact_floor_target(smooth_sequence(aligned_seq, fps), vis, image_seq, fps)
        np.save(os.path.join(OUT_DIR, f"{base}_refined.npy"), refined_seq)
        # unity plays frames in order: invalid (nan) frames are left out
        export_unity_csv(refined_seq[~np.isnan(refined_seq[:, 0, 0])], os.path.join(OUT_DIR, f"{base}_refined.csv"))

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    vis = PoseViser(fps=60)
    raw = np.load(f"./data/processed/{base}_target.npy")
    print(raw.shape)
    vis.play_sequence(raw)


if __name__ == "__main__":
    main()
