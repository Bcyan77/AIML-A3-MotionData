import os, sys, subprocess
from multiprocessing import Pool
from glob import glob
import cv2
import numpy as np
import imageio_ffmpeg
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import (load_raw_keypoints, create_height_corrected_target,
                                          load_aligned_keypoints, create_visible_foot_target, smooth_sequence,
                                          valid_segments, load_image_keypoints, create_contact_floor_target)
from scipy.ndimage import uniform_filter1d
from utils.viser_test import POSE_CONNECTIONS

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
VIDEO_OUT_DIR = os.path.join(ROOT, "report", "videos")
os.makedirs(VIDEO_OUT_DIR, exist_ok=True)

W, H, SCALE = 300, 420, 160  # panel size (px), metres -> px
# (title, step, colour bgr, where y = 0 is drawn)
PANELS = [("raw: hip at y = 0", "raw", (150, 150, 150), H // 2),
          ("provided", "provided", (60, 60, 230), H - 40),
          ("S3 0.2 s, floor: visible feet", "S3_0.2", (60, 150, 0), H - 40),
          ("S4: floor from feet in contact", "S4", (200, 120, 0), H - 40)]


def load(name):
    # every step on the video timeline (T,33,3), nan where there is no pose
    path = os.path.join(RAW_KEYPOINTS_DIR, f"{name}.npz")
    frames = np.unique(np.load(path, allow_pickle=True)["data"][:, 0]).astype(int)
    raw = load_raw_keypoints(path).astype(float)

    def timeline(seq):
        out = np.full((frames.max() + 1, 33, 3), np.nan)
        out[frames] = seq
        return out

    s1, vis, fps = load_aligned_keypoints(path)
    return frames, fps, {"raw": timeline(raw), "provided": timeline(create_height_corrected_target(raw)), "S1": s1,
                         "S2": create_visible_foot_target(s1, vis),
                         # S3 with two windows, to compare: smoothed, then the floor (S1 -> S3 -> S2)
                         "S3_0.15": create_visible_foot_target(smooth_sequence(s1, fps, 0.15), vis),
                         "S3_0.2": create_visible_foot_target(smooth_sequence(s1, fps, 0.2), vis),
                         # S4: the floor only from feet standing on the floor (2d contact)
                         "S4": create_contact_floor_target(smooth_sequence(s1, fps, 0.2), vis,
                                                           load_image_keypoints(path, len(s1)), fps),
                         "vis": vis}


def faded(color):
    # joints the model does not see (visibility < 0.5): its guess, drawn pale
    return tuple(int(c + (255 - c) * 0.75) for c in color)


def draw_pose(canvas, pts, x0, y0, color, vis):
    px = np.stack([x0 + pts[:, 0] * SCALE, y0 - pts[:, 1] * SCALE], axis=1).astype(int)
    seen = ~(vis < 0.5)  # nan (no visibility) counts as seen
    for a, b in POSE_CONNECTIONS:
        cv2.line(canvas, tuple(px[a]), tuple(px[b]), color if seen[a] and seen[b] else faded(color), 3, cv2.LINE_AA)
    cv2.circle(canvas, tuple(px[0]), 6, color, -1)  # nose
    for j in (29, 30, 31, 32):  # heels and toes, red when on y = 0
        c = (0, 0, 255) if abs(pts[j, 1]) <= 0.01 else color
        cv2.circle(canvas, tuple(px[j]), 5, c if seen[j] else faded(c), -1)


def render(name):
    frames, _, seqs = load(name)
    cap = cv2.VideoCapture(os.path.join(RAW_VIDEO_DIR, f"{name}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    out_path = os.path.join(VIDEO_OUT_DIR, f"{name}.mp4")
    tmp_path = out_path.replace(".mp4", "_tmp.mp4")
    writer = cv2.VideoWriter(tmp_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W * (len(PANELS) + 1), H))
    f = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        canvas = np.full((H, W * (len(PANELS) + 1), 3), 255, np.uint8)
        fh, fw = frame.shape[:2]
        s = min(W / fw, H / fh)
        small = cv2.resize(frame, (int(fw * s), int(fh * s)))
        oy, ox = (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
        canvas[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small
        for k, (title, step, color, y0) in enumerate(PANELS):
            x = W * (k + 1)
            cv2.line(canvas, (x + 10, y0), (x + W - 10, y0), (0, 0, 0), 1)
            cv2.putText(canvas, title, (x + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            seq = seqs[step]
            if f < len(seq) and not np.isnan(seq[f, 0, 0]):
                draw_pose(canvas, seq[f], x + W // 2, y0, color, seqs["vis"][f] if f < len(seqs["vis"]) else np.full(33, np.nan))
            else:
                no_pose = f >= len(seqs["raw"]) or np.isnan(seqs["raw"][f, 0, 0])
                cv2.putText(canvas, "no pose" if no_pose else "masked", (x + 100, H // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(canvas, f"frame {f}  {f / fps:.1f}s", (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        writer.write(canvas)
        f += 1
    writer.release()
    # h.264 so that any player can open it
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", tmp_path,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out_path], check=True)
    os.remove(tmp_path)
    print(f"{name}: {f} frames, {len(frames)} with pose -> {out_path}")


LIMBS = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]


def explore(names):
    # problems of the raw data and of the provided method, one row per video
    rows = []
    for name in names:
        frames, fps, seqs = load(name)
        raw = seqs["raw"][frames]  # frames without pose skipped, as in p1_2
        vis = np.load(os.path.join(RAW_KEYPOINTS_DIR, f"{name}.npz"), allow_pickle=True)["data"][:, 5]
        vis = vis.astype(float).reshape(-1, 33)
        below = raw[:, :, 1] - np.minimum(raw[:, 31, 1], raw[:, 32, 1])[:, None]
        gaps = np.where(np.diff(frames) > 1)[0]
        # S1: one-frame jumps only between neighbouring valid frames
        s1 = seqs["S1"]
        s1_step = np.linalg.norm(np.diff(s1, axis=0), axis=2).max(axis=1)  # nan next to an invalid frame
        raw_ok = ~np.isnan(seqs["raw"][:, 0, 0])
        rows.append(dict(
            video=name, tier=name[:2], fps=round(fps), frames=len(frames),
            vis_upper=vis[:, 11:17].mean(), vis_lower=vis[:, 25:33].mean(),
            floor_from_unseen_feet=(vis[:, 27:33].mean(axis=1) < 0.5).mean() * 100,  # % frames
            clamp_max_cm=max(0.0, -below.min() * 100),
            gaps=len(gaps), gap_frames=int((np.diff(frames) - 1).sum()),
            gap_jump_cm=max([np.linalg.norm(raw[g + 1] - raw[g], axis=1).max() * 100 for g in gaps], default=0.0),
            raw_max_jump_cm=np.linalg.norm(np.diff(raw, axis=0), axis=2).max() * 100,
            s1_masked=int((raw_ok & np.isnan(s1[:, 0, 0])).sum()),
            s1_max_jump_cm=np.nanmax(s1_step) * 100,
        ))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "report"), exist_ok=True)
    df.to_csv(os.path.join(ROOT, "report", "explore.csv"), index=False, float_format="%.3f")
    pd.set_option("display.width", 250)
    print(df.drop(columns="tier").round(2).to_string())
    g = df.drop(columns="video").groupby("tier")
    print((g.mean().round(2).astype(str) + " ± " + g.std().round(2).astype(str)).T.to_string())


def moving_average(seq, fps, window_sec):
    out = seq.copy()
    n = int(round(window_sec * fps)) // 2 * 2 + 1
    for a, b in valid_segments(seq):
        out[a:b] = uniform_filter1d(seq[a:b], n, axis=0, mode="nearest")
    return out


def jitter(seq):
    # mean |2nd difference| of all joints, mm per frame^2, valid frames only
    return np.nanmean(np.linalg.norm(np.diff(seq, 2, axis=0), axis=2)) * 1000


def rom_kept(seq, ref):
    # median over joints and axes of the range of motion kept (%)
    rng = lambda s: np.nanmax(s, axis=0) - np.nanmin(s, axis=0)
    return np.nanmedian(rng(seq) / rng(ref)) * 100


def window_sweep(names, windows=(0.1, 0.15, 0.2, 0.3, 0.4, 0.5)):
    # S3: how much jitter goes and how much motion stays, savitzky-golay vs moving average
    rows = []
    for name in names:
        path = os.path.join(RAW_KEYPOINTS_DIR, f"{name}.npz")
        s1, vis, fps = load_aligned_keypoints(path)
        ref = create_visible_foot_target(s1, vis)
        for w in windows:
            for filt, smooth in [("savgol", lambda: smooth_sequence(s1, fps, w)),
                                 ("moving_avg", lambda: moving_average(s1, fps, w))]:
                if filt == "savgol" and int(round(w * fps)) // 2 * 2 + 1 <= 3:
                    continue  # polyorder 2 needs more than 3 frames
                seq = create_visible_foot_target(smooth(), vis)
                rows.append(dict(video=name, tier=name[:2], filter=filt, window=w,
                                 jitter_left=jitter(seq) / jitter(ref) * 100, rom_kept=rom_kept(seq, ref)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "report", "window_sweep.csv"), index=False, float_format="%.2f")
    g = df.groupby(["filter", "window", "tier"])[["jitter_left", "rom_kept"]]
    t = g.mean().round(1).astype(str) + " ± " + g.std().round(1).astype(str)
    print(t.unstack("tier").to_string())


def video_hip_height(path, s1):
    # check without 3d: hip above the floor line in the picture, in leg lengths, turned into cm
    # with the 3d leg length (fixed camera assumed)
    img = load_image_keypoints(path, len(s1))
    floor_line = np.nanpercentile(img[:, 27:33, 1].max(axis=1), 90)
    leg_img = np.nanmedian(np.linalg.norm(img[:, [23, 24]] - img[:, [27, 28]], axis=2))
    leg_3d = np.nanmedian(np.linalg.norm(s1[:, [23, 24]] - s1[:, [27, 28]], axis=2))
    hip = (floor_line - img[:, [23, 24], 1].mean(axis=1)) / leg_img * leg_3d * 100
    hip[np.isnan(s1[:, 0, 0])] = np.nan
    return hip


def video_hip_spread(path, s1):
    # 5~95 % range of video_hip_height
    hip = video_hip_height(path, s1)
    ok = ~np.isnan(hip)
    return np.nanpercentile(hip[ok], 95) - np.nanpercentile(hip[ok], 5)


def summary(names):
    # provided method vs final output (S1 -> S3 0.2 s -> S4), one row per video
    rows = []
    hip = lambda q: q[:, [23, 24], 1].mean(axis=1)
    spread = lambda h: (np.nanpercentile(h, 95) - np.nanpercentile(h, 5)) * 100
    for name in names:
        path = os.path.join(RAW_KEYPOINTS_DIR, f"{name}.npz")
        frames, fps, s = load(name)
        prov, final, vis = s["provided"][frames], s["S4"], s["vis"]
        raw_vis = vis[frames]
        below_raw = s["raw"][frames][:, :, 1] - np.minimum(s["raw"][frames][:, 31, 1], s["raw"][frames][:, 32, 1])[:, None]
        rows.append(dict(
            video=name, tier=name[:2],
            masked_frames=int((~np.isnan(s["raw"][:, 0, 0]) & np.isnan(final[:, 0, 0])).sum()),
            jitter_provided=jitter(prov), jitter_final=jitter(final),
            hip_jitter_provided=np.nanmean(np.abs(np.diff(hip(prov), 2))) * 1000,
            hip_jitter_final=np.nanmean(np.abs(np.diff(hip(final), 2))) * 1000,
            clamp_cut_provided=int((below_raw < 0).sum()),
            below_visible_final=int(((final[:, :, 1] < 0) & (vis >= 0.5)).sum()),
            rom_kept_final=rom_kept(s["S3_0.2"], s["S2"]),
            hip_spread_video=video_hip_spread(path, s["S1"]),
            hip_spread_provided=spread(hip(prov)), hip_spread_final=spread(hip(final)),
            limb_cv_provided=np.mean([np.nanstd(l) / np.nanmean(l) for l in
                                      (np.linalg.norm(prov[:, a] - prov[:, b], axis=1) for a, b in LIMBS)]) * 100,
            limb_cv_final=np.mean([np.nanstd(l) / np.nanmean(l) for l in
                                   (np.linalg.norm(final[:, a] - final[:, b], axis=1) for a, b in LIMBS)]) * 100,
            low_vis_wrist=np.mean(raw_vis[:, [15, 16]] < 0.5) * 100,
        ))
    df = pd.DataFrame(rows)
    df["jitter_left"] = df.jitter_final / df.jitter_provided * 100
    df.to_csv(os.path.join(ROOT, "report", "summary.csv"), index=False, float_format="%.3f")
    pd.set_option("display.width", 250)
    print(df.drop(columns="tier").round(1).to_string())
    g = df.drop(columns="video").groupby("tier")
    print((g.mean().round(1).astype(str) + " ± " + g.std().round(1).astype(str)).T.to_string())


def figures():
    # data for the report charts (hip height over time) and frames from the comparison videos
    fig_dir = os.path.join(ROOT, "report", "figs")
    os.makedirs(fig_dir, exist_ok=True)
    rows = []
    hip = lambda q: q[:, [23, 24], 1].mean(axis=1) * 100
    for name in ["T3_chair_side_hSjyzHNwoJ0", "T4_dance3_front__Hf-ifxiRh8"]:
        path = os.path.join(RAW_KEYPOINTS_DIR, f"{name}.npz")
        frames, fps, s = load(name)
        t = np.arange(len(s["S1"])) / fps
        rows.append(pd.DataFrame(dict(video=name, t=t, provided=hip(s["provided"][:len(t)]), s3_s2=hip(s["S3_0.2"][:len(t)]),
                                      final=hip(s["S4"][:len(t)]), video_2d=video_hip_height(path, s["S1"]))))
    pd.concat(rows).to_csv(os.path.join(ROOT, "report", "hip_timeline.csv"), index=False, float_format="%.2f")

    for name, f, tag in [("T3_desk_front_BNxJYAHT1-I", 1187, "desk_fake_pose"),
                         ("T3_chair_side_hSjyzHNwoJ0", 537, "chair_feet_up"),
                         ("T3_chair_side_hSjyzHNwoJ0", 60, "chair_arm_out")]:
        cap = cv2.VideoCapture(os.path.join(VIDEO_OUT_DIR, f"{name}.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if ok:
            cv2.imwrite(os.path.join(fig_dir, f"frame_{tag}.png"), img)
    print(f"figures -> {fig_dir}")


def variants(names):
    # tries that were dropped inside a cycle, measured again (S2 first try, S4 first and second tries)
    rows = []
    hip = lambda q: q[:, [23, 24], 1].mean(axis=1)
    for name in names:
        path = os.path.join(RAW_KEYPOINTS_DIR, f"{name}.npz")
        s1, vis, fps = load_aligned_keypoints(path)
        img = load_image_keypoints(path, len(s1))
        sm = smooth_sequence(s1, fps)
        tries = {"S2 try 1 (visible joints)": create_visible_foot_target(s1, vis, all_feet=False),
                 "S2 final (all feet if one seen)": create_visible_foot_target(s1, vis),
                 "S4 try 1 (contact only)": create_contact_floor_target(sm, vis, img, fps, min_contact=0, floor_down=False),
                 "S4 try 2 (+ floor down)": create_contact_floor_target(sm, vis, img, fps, min_contact=0),
                 "S4 final (+ fallback)": create_contact_floor_target(sm, vis, img, fps)}
        for t, q in tries.items():
            v = q[:, :, 1][vis >= 0.5]
            rows.append(dict(video=name, tier=name[:2], try_=t,
                             hip_jitter=np.nanmean(np.abs(np.diff(hip(q), 2))) * 1000,
                             below_visible_max_cm=max(0.0, -np.nanmin(v) * 100),
                             hip_spread=(np.nanpercentile(hip(q), 95) - np.nanpercentile(hip(q), 5)) * 100))
    df = pd.DataFrame(rows).rename(columns={"try_": "try"})
    df.to_csv(os.path.join(ROOT, "report", "variants.csv"), index=False, float_format="%.3f")
    pd.set_option("display.width", 250)
    print(df.pivot(index="video", columns="try", values=["hip_jitter", "below_visible_max_cm", "hip_spread"]).round(1).to_string())


def main():
    if "--variants" in sys.argv:
        variants(sorted(os.path.basename(p)[:-4] for p in glob(f"{RAW_KEYPOINTS_DIR}/*.npz")))
        return
    if "--figures" in sys.argv:
        figures()
        return
    if "--summary" in sys.argv:
        summary(sorted(os.path.basename(p)[:-4] for p in glob(f"{RAW_KEYPOINTS_DIR}/*.npz")))
        return
    if "--sweep" in sys.argv:
        window_sweep(sorted(os.path.basename(p)[:-4] for p in glob(f"{RAW_KEYPOINTS_DIR}/*.npz")))
        return
    explore_only = "--explore" in sys.argv
    names = [a for a in sys.argv[1:] if a != "--explore"]
    names = names or sorted(os.path.basename(p)[:-4] for p in glob(f"{RAW_KEYPOINTS_DIR}/*.npz"))
    if explore_only:
        explore(names)
        return
    with Pool(processes=min(len(names), os.cpu_count() // 2)) as pool:  # one video per process
        pool.map(render, names)


if __name__ == "__main__":
    main()
