import subprocess
import time
import os

base_dir = os.path.dirname(os.path.dirname(__file__))

while True:
    print("Running training...")

    subprocess.run(
    ["python", os.path.join(base_dir, "src", "train.py")],
    capture_output=False,
    text=True
)
    print("Sleeping for 60 seconds...")
    time.sleep(60)