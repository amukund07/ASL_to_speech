import argparse, csv, sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from tqdm import tqdm

POSE_IDX = [0, 11, 12, 13, 14, 15, 16] 
FEAT_DIM = 63 + 63 + len(POSE_IDX) * 3 + 6 + 3  
MAX_SIDE = 480  

_hand = _pose = None
_ts = 0  


def init_worker(hand_path, pose_path):
    global _hand, _pose
    cv2.setNumThreads(1)
    _hand = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=hand_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )
    _pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=pose_path),
            running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    )


def to_px(lms, w, h):
  
    return np.array([[l.x * w, l.y * h, l.z * w] for l in lms], dtype=np.float32)


def norm_hand(lms, w, h):
    pts = to_px(lms, w, h)
    rel = pts - pts[0]
    scale = np.linalg.norm(rel[:, :2], axis=1).max()
    if scale < 1e-6:
        scale = 1.0
    return (rel / scale).reshape(-1), pts[0]


def frame_features(rgb, ts, w, h):
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    hres = _hand.detect_for_video(mp_img, ts)
    pres = _pose.detect_for_video(mp_img, ts)

    feat = np.zeros(FEAT_DIM, dtype=np.float32)

  
    body = None
    if pres.pose_landmarks:
        pts = to_px(pres.pose_landmarks[0], w, h)
        sel = pts[POSE_IDX]
        mid = (pts[11] + pts[12]) / 2
        width = np.linalg.norm(pts[11, :2] - pts[12, :2])
        if width > 1e-6:
            body = (mid, width)
            feat[126:147] = ((sel - mid) / width).reshape(-1)
            feat[153 + 2] = 1.0  

  
    best = {}
    for lms, hd in zip(hres.hand_landmarks, hres.handedness):
        cat = hd[0].category_name
        if cat not in best or hd[0].score > best[cat][0]:
            best[cat] = (hd[0].score, lms)

    for cat, slot, wrist_slot, flag in (("Left", 0, 147, 153), ("Right", 63, 150, 154)):
        if cat in best:
            vec, wrist_px = norm_hand(best[cat][1], w, h)
            feat[slot:slot + 63] = vec
            feat[flag] = 1.0
            if body is not None:
                feat[wrist_slot:wrist_slot + 3] = (wrist_px - body[0]) / body[1]
    return feat


def process_video(job):
    global _ts
    video_path, out_path, stride = job
    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return ("fail", str(video_path), "cannot open", 0, 0.0)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps < 1 or fps > 120:
            fps = 30.0
        step = 1000.0 / fps * stride

        feats, i, n_read = [], 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n_read += 1
            if (n_read - 1) % stride:
                continue
            h, w = frame.shape[:2]
            s = MAX_SIDE / max(h, w)
            if s < 1:
                frame = cv2.resize(frame, (int(w * s), int(h * s)))
                h, w = frame.shape[:2]
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            feats.append(frame_features(rgb, int(_ts + i * step), w, h))
            i += 1
        cap.release()
        _ts += int(i * step) + 1000

        if not feats:
            return ("fail", str(video_path), "no frames", 0, 0.0)
        arr = np.stack(feats).astype(np.float32)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, arr)
        hand_ratio = float(((arr[:, 153] + arr[:, 154]) > 0).mean())
        return ("ok", str(video_path), "", len(arr), hand_ratio)
    except Exception as e:
        return ("fail", str(video_path), repr(e), 0, 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")  
    ap.add_argument("--out", default="landmarks")
    ap.add_argument("--models", default="models")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--stride", type=int, default=2, help="process every Nth frame")
    ap.add_argument("--glosses", default=None, help="optional txt file, one gloss per line")
    ap.add_argument("--limit", type=int, default=0, help="only first N rows per split (testing)")
    a = ap.parse_args()

    root, out = Path(a.root), Path(a.out)
    hand_path = r"C:\Asl\ASL_Citizen\hand_landmarker.task"     
    pose_path = r"C:\Asl\ASL_Citizen\pose_landmarker_lite.task" 

    keep = None
    if a.glosses:
        keep = {l.strip().upper() for l in open(a.glosses) if l.strip()}

    for split in a.splits:
        df = pd.read_csv(root / "splits" / f"{split}.csv")
        df.columns = [c.strip() for c in df.columns]
        if keep is not None:
            df = df[df["Gloss"].str.upper().isin(keep)]
        if a.limit:
            df = df.head(a.limit)

        jobs, meta = [], {}
        for _, r in df.iterrows():
            vp = root / "videos" / r["Video file"]
            op = out / split / (Path(r["Video file"]).stem + ".npy")
            meta[str(vp)] = (op, r)
            if not op.exists():  # resumable
                jobs.append((vp, op, a.stride))

        print(f"[{split}] rows={len(df)}  to process={len(jobs)}")
        man_path = out / f"manifest_{split}.csv"
        out.mkdir(parents=True, exist_ok=True)
        new = not man_path.exists()
        fail_log = open(out / f"failed_{split}.txt", "a")

        with open(man_path, "a", newline="") as mf, \
             Pool(a.workers, initializer=init_worker, initargs=(hand_path, pose_path)) as pool:
            w = csv.writer(mf)
            if new:
                w.writerow(["npy_path", "participant", "video", "gloss", "asl_lex_code",
                            "n_frames", "hand_ratio"])
            for status, vp, err, n, ratio in tqdm(
                    pool.imap_unordered(process_video, jobs, chunksize=4), total=len(jobs)):
                if status == "ok":
                    op, r = meta[vp]
                    w.writerow([op.as_posix(), r["Participant ID"], r["Video file"],
                                r["Gloss"], r["ASL-LEX Code"], n, f"{ratio:.3f}"])
                else:
                    fail_log.write(f"{vp}\t{err}\n")
        fail_log.close()


if __name__ == "__main__":
    main()