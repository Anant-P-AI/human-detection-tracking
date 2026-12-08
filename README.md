# Human detection and tracking in video

A four-student B.Tech computer vision project at Shri Vaishnav Vidyapeeth Vishwavidyalaya. The application detects people in recorded video and assigns anonymous track IDs. A reviewer can select a person in the playback window and inspect what happens to their track when they leave view or pass behind someone.

## How it works

1. YOLO11n detects people. BoT-SORT tracks detections across frames.
2. To reconnect an interrupted track, the recovery module compares a new detection with saved MobileNetV2 features and upper- and lower-body color histograms. A position estimate from recent motion contributes to the match score.
3. OpenCV renders the annotated video. CSV files record frame-level track data and timestamped events, including entry into an optional user-drawn zone.

## Run locally

Use a Python environment with a desktop display. From the repository root, install the dependencies and put a video you have permission to process in the same directory as `tracker_app.py`, named `test_video.mp4`.

```sh
python -m pip install -r requirements.txt
python tracker_app.py
```

The first run requires internet access for pretrained model weights. In the zone editor, left-click to add points and press Enter to confirm, or press S to skip. During playback, click a track to select it, C to clear the selection, or Q to quit. Results are written under `outputs/`. Similar clothing or long absences can lead to a wrong match. The repository contains no benchmark accuracy claim.
