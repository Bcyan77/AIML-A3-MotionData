import os, sys, time, threading
from glob import glob
import cv2
import numpy as np
import viser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from scripts.p1_3_compare import load
from utils.viser_test import POSE_CONNECTIONS

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
# (step, colour), shown left to right
# (step, colour, shown at start)
STEPS = [("raw", (150, 150, 150), True), ("provided", (230, 60, 60), True),
         ("S1", (160, 100, 220), False), ("S2", (240, 160, 0), False),
         ("S3_0.15", (0, 170, 170), False), ("S3_0.2", (40, 160, 60), True), ("S4", (0, 120, 200), True)]
OFFSET = 1.2  # metres between skeletons


def to_viser(pts):
    # data is y-up, viser is z-up
    return np.stack([pts[..., 0], -pts[..., 2], pts[..., 1]], axis=-1)


def main():
    names = sorted(os.path.basename(p)[:-4] for p in glob(f"{RAW_KEYPOINTS_DIR}/*.npz"))
    server = viser.ViserServer(port=8080)
    print("Open browser -> http://localhost:8080")
    server.scene.add_grid("/floor", width=4.0, height=3.0, plane="xy", cell_size=0.2)

    handles, labels = {}, {}
    colors = {step: color for step, color, _ in STEPS}
    for step, color, _ in STEPS:
        handles[step] = (
            server.scene.add_point_cloud(f"/{step}/joints", points=np.zeros((33, 3)), colors=color, point_size=0.03),
            server.scene.add_line_segments(f"/{step}/bones", points=np.zeros((len(POSE_CONNECTIONS), 2, 3)),
                                           colors=color, line_width=3.0),
        )
        labels[step] = server.scene.add_label(f"/{step}/label", step)

    video = server.gui.add_dropdown("video", tuple(names))
    play = server.gui.add_checkbox("play", True)
    info = server.gui.add_markdown("")
    # which processing steps to show, side by side in this order
    with server.gui.add_folder("steps"):
        shown = {step: server.gui.add_checkbox(step, on) for step, _, on in STEPS}
    image = server.gui.add_image(np.zeros((360, 200, 3), np.uint8), label="source", format="jpeg", jpeg_quality=70)
    # one slider for every video, its range follows the video
    slider = server.gui.add_slider("frame", min=0, max=1, step=1, initial_value=0)
    state = {"version": 0}
    lock = threading.RLock()  # slider callback, play loop and video change share the state

    def show(i):
        with lock:
            i = min(i, len(state["frames"]) - 1)
            on = [step for step, _, _ in STEPS if shown[step].value]
            for step, _, _ in STEPS:
                pts = state["seqs"][step][i]
                labels[step].visible = step in on
                # hidden when not chosen, or where there is no pose or it was masked
                visible = step in on and not np.isnan(pts[0, 0])
                handles[step][0].visible = handles[step][1].visible = visible
                if step in on:
                    k = on.index(step)
                    labels[step].position = (k * OFFSET, 0.0, 2.0)
                if visible:
                    p = to_viser(pts) + [k * OFFSET, 0.0, 0.0]
                    handles[step][0].points = p
                    handles[step][1].points = np.array([[p[a], p[b]] for a, b in POSE_CONNECTIONS])
                    # joints the model does not see (visibility < 0.5) drawn pale
                    color = np.array(colors[step], float)
                    pale = color + (255 - color) * 0.75
                    seen = ~(state["seqs"]["vis"][i] < 0.5)
                    handles[step][0].colors = np.where(seen[:, None], color, pale).astype(np.uint8)
                    bone = np.array([seen[a] and seen[b] for a, b in POSE_CONNECTIONS])
                    handles[step][1].colors = np.repeat(np.where(bone[:, None], color, pale)[:, None], 2, axis=1).astype(np.uint8)
            f = i  # every step is on the video timeline
            info.content = f"frame {f} ({f / state['fps']:.2f} s), {state['fps']:.0f} fps"
            # same video frame as the pose: read on, or seek after a jump or a frame without pose
            if 0 < f - state["next"] < 30:  # small skip: grab is faster than seek
                for _ in range(f - state["next"]):
                    state["cap"].grab()
            elif f != state["next"]:
                state["cap"].set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = state["cap"].read()
            state["next"] = f + 1
            if ok:
                img = cv2.resize(img, (int(img.shape[1] * 360 / img.shape[0]), 360))
                image.image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def set_video(name):
        with lock:
            _, state["fps"], state["seqs"] = load(name)
            state["frames"] = np.arange(len(state["seqs"]["raw"]))
            state["cap"] = cv2.VideoCapture(os.path.join(RAW_VIDEO_DIR, f"{name}.mp4"))
            state["next"] = 0
            state["version"] += 1  # tells the play loop to restart its clock
            slider.max = len(state["frames"]) - 1
            slider.value = 0
            show(0)

    slider.on_update(lambda _: show(int(slider.value)))

    @server.on_client_connect
    def _(client):
        # look from the front (-y), skeletons left to right in STEPS order
        n = sum(on for _, _, on in STEPS)
        client.camera.position = ((n - 1) * OFFSET / 2, -5.0, 1.4)
        client.camera.look_at = ((n - 1) * OFFSET / 2, 0.0, 0.6)

    video.on_update(lambda _: set_video(video.value))
    for box in shown.values():
        box.on_update(lambda _: show(int(slider.value)))
    set_video(names[0])
    try:
        anchor, last = None, None
        while True:
            now = time.perf_counter()
            # restart the clock after pause, slider drag or video change
            if not play.value or anchor is None or anchor[2] != state["version"] or int(slider.value) != last:
                anchor = (now, int(slider.value), state["version"])
            if play.value:
                # frame from elapsed time: a slow loop skips frames instead of playing slower
                i = (anchor[1] + int((now - anchor[0]) * state["fps"])) % len(state["frames"])
                if i != int(slider.value):
                    slider.value = i
            last = int(slider.value)
            time.sleep(0.005)
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
