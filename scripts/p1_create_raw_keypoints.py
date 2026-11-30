# scripts/download_and_extract.py

import os
import sys
from multiprocessing import Pool
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def download_youtube(url, label):
    yt = YouTube(url)
    # name = yt.title.replace(" ", "_").replace("/", "_")
    name = f"{label}_{yt.video_id}"  # tier_motion_view_id, titles can break windows file names
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    pose_rows = []
    image_rows = []  # 2d position in the picture (0~1), same row order as pose_rows

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })
            for lm in res.pose_landmarks.landmark:
                image_rows.append((lm.x, lm.y))

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    # np.savez(out_path, data=df.to_numpy())
    np.savez(out_path, data=df.to_numpy(), fps=fps, image=np.array(image_rows))  # fps: seconds -> frames, image: foot contact
    print(f"📌 Saved 3D keypoints → {out_path}")

def main():
    # url_list=["https://youtube.com/shorts/fNvA0dU5fZM?si=FFBbj_IprAQ4S_fs",
    # "https://youtube.com/shorts/rCECyHdKGnA?si=CQ_qbTmh2p0k3oJ3",
    # "https://youtube.com/shorts/GX6Tl9KtQgE?si=hNApdx7ZNOY_U0su",
    # 'https://youtube.com/shorts/Xuzazm0VAik?si=2ugZmNk6XtKHCkxe',
    # "https://youtube.com/shorts/Z5IKezdRTKU?si=n7hRZHvkP2Z809hy",
    # "https://youtube.com/shorts/-XgnHvuScP8?si=yxnOz7JfpsjHnv7q"]
    # url_list = ["https://youtube.com/shorts/vl8sBA0oIYU?si=4qZn3gt-5u2hs2YY",
    #             "https://youtube.com/shorts/xXNFSn_GU7Y?si=xh9T-XFXJxbsSA5I",
    #             "https://youtube.com/shorts/cakv_6_PTBA?si=gqxtP8QKsfpJGsoY",
    #             "https://youtube.com/shorts/N62KmR7zN0A?si=vstkCnOmTsC60D1x",
    #             "https://youtube.com/shorts/3tvVRaFbKKE?si=afZR4ymGQJWGhvRQ"
    #             ]
    #url_list=["https://youtube.com/shorts/ogufY7Ak7dU?si=QnjmZOwAR0nAhRn-"]
    # url_list=["https://youtube.com/shorts/-5LhNSMBrEs?si=2QPPzJ2rRr5jDduz",
    #           "https://youtube.com/shorts/bT2iY8IjEU0?si=oeAC9nITvjEihN4N",
    #           "https://youtube.com/shorts/pILmKQe5V94?si=NxizuiMq1_wAk0oW"]
    # url_list=["https://youtube.com/shorts/636IhyuvN-4?si=mbA9cwv1UcDXlG-_",
    #           "https://youtube.com/shorts/4Ntle88WdKU?si=CaS2ZVKJzPsHAEHr",
    #           "https://youtube.com/shorts/p8eMhRdeX4g?si=Rn84gSdaR0aLualY",]
    # url_list=["https://youtube.com/shorts/ATYX9LAbpdY?si=ZYhnxaaltSJROsCA"]
    url_list=[
        # T1: large, clear motion
        ("T1_squat_side", "https://youtube.com/shorts/3fl7uYmiMVw"),
        ("T1_jumpingjack_front", "https://youtube.com/shorts/qrqr294AtA8"),
        ("T1_lunge_side", "https://youtube.com/shorts/EFGjZa3OLdQ"),
        # T2: small, repeated motion of one body part
        ("T2_armcircle_front", "https://youtube.com/shorts/PulZUNcnwuI"),
        ("T2_elbowcircle_upperbody", "https://youtube.com/shorts/rB0qSl1I-fc"),
        ("T2_seatedcurl_front", "https://youtube.com/shorts/g4Rv4u4wROI"),
        # T3: body partly hidden
        ("T3_desk_front", "https://youtube.com/shorts/BNxJYAHT1-I"),
        ("T3_standingdesk_side", "https://youtube.com/shorts/98OHvhByZ9k"),
        ("T3_chair_side", "https://youtube.com/shorts/hSjyzHNwoJ0"),
        # T4: fast, unusual motion (dance)
        ("T4_dance1_front", "https://youtube.com/shorts/6ki4JaRv_9g"),
        ("T4_dance2_front", "https://youtube.com/shorts/_YCJbUzPVmU"),
        ("T4_dance3_front", "https://youtube.com/shorts/_Hf-ifxiRh8"),
    ]
    # for label, url in url_list:
    #     video_path, name = download_youtube(url, label)
    #     extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
    #     # Optional : Diverse Types of Data

    # download one by one, then extract in parallel.
    # one new process (and pose model) per video: no tracking state carried from the previous video
    jobs = [download_youtube(url, label) for label, url in url_list]
    with Pool(processes=min(len(jobs), os.cpu_count() // 2), maxtasksperchild=1) as pool:
        pool.starmap(extract_3d_keypoints, [(path, RAW_KEYPOINT_DIR, name) for path, name in jobs])

if __name__ == "__main__":
    main()
