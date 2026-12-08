import csv
from datetime import datetime
from pathlib import Path

class EventLogger:
    HEADER = ["timestamp", "video_time_s", "track_id", "event", "frame", "details"]

    # Opens or creates the CSV file and writes the column headers.
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.path.exists() or self.path.stat().st_size == 0
        
        # Open in append mode so we don't overwrite previous runs
        self.file = self.path.open("a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        if is_new:
            self.writer.writerow(self.HEADER)
            self.file.flush()

    # Adds a new row to the CSV file whenever a major tracking event happens.
    def log(self, track_id, event, frame, details="", video_time=0.0):
        self.writer.writerow([datetime.now().isoformat(timespec="seconds"),
                              f"{video_time:.2f}", track_id, event, frame, details])
        self.file.flush()

    # Safely closes the CSV file connection.
    def close(self):
        if not self.file.closed:
            self.file.close()

    # Setup for context manager (using 'with' statement).
    def __enter__(self):
        return self

    # Teardown for context manager.
    def __exit__(self, *exc):
        self.close()
