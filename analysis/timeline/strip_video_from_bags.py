#!/usr/bin/env python3
"""Copy study rosbags without any video or audio topics.

Reads every bag under ~/gen3_study_data/<participant>/<condition>_<timestamp>/
and writes a copy containing every topic EXCEPT camera images and audio
(participant-identifiable) into
~/deidentified_study_data/rosbags_novideo/<participant>/<same bag name>/.

The originals are never modified. Nothing else from the participant folders
(interview.txt, yaml configs, ...) is copied.

Usage (source ROS first):
    source /opt/ros/kilted/setup.bash
    python3 strip_video_from_bags.py              # all participants
    python3 strip_video_from_bags.py 8            # just p8
    python3 strip_video_from_bags.py 8 9 10       # several
Options:
    --src DIR   (default ~/gen3_study_data)
    --dst DIR   (default $CQHRI_DATA/rosbags_novideo)
    --force     overwrite an existing output bag
"""
import argparse
import os
import re
import shutil
import sys

import rosbag2_py

# Dropped if the topic NAME matches this...
DROP_NAME_RE = re.compile(r"camera|image|video|audio|webcam", re.IGNORECASE)
# ...or if its message TYPE matches this.
DROP_TYPE_RE = re.compile(
    r"sensor_msgs/msg/(Compressed)?Image|sensor_msgs/msg/CameraInfo|audio|ffmpeg|theora",
    re.IGNORECASE,
)


def is_bag_dir(path):
    return os.path.isdir(path) and any(
        f.endswith((".mcap", ".db3")) for f in os.listdir(path)
    )


def storage_id_for(path):
    return "sqlite3" if any(f.endswith(".db3") for f in os.listdir(path)) else "mcap"


def strip_bag(src, dst):
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=src, storage_id=storage_id_for(src)),
        rosbag2_py.ConverterOptions("", ""),
    )
    topics = reader.get_all_topics_and_types()
    keep, drop = [], []
    for t in topics:
        (drop if DROP_NAME_RE.search(t.name) or DROP_TYPE_RE.search(t.type) else keep).append(t)

    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=dst, storage_id="mcap"),
        rosbag2_py.ConverterOptions("", ""),
    )
    for t in keep:
        writer.create_topic(t)

    reader.set_filter(rosbag2_py.StorageFilter(topics=[t.name for t in keep]))
    n = 0
    while reader.has_next():
        msg = reader.read_next()
        topic, data, stamp = msg[0], msg[1], msg[2]
        writer.write(topic, data, stamp)
        n += 1
    del writer  # finalizes metadata.yaml
    return keep, drop, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("participants", nargs="*")
    ap.add_argument("--src", default=os.path.expanduser("~/gen3_study_data"))
    ap.add_argument("--dst", default=os.path.join(os.path.expanduser(os.environ.get(
        "CQHRI_DATA", "~/Dropbox/Research/CQHRI/deidentified_study_data")), "rosbags_novideo"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    pids = args.participants or sorted(
        (d for d in os.listdir(args.src) if os.path.isdir(os.path.join(args.src, d)) and d.isdigit()),
        key=int,
    )
    failures = []
    for pid in pids:
        pdir = os.path.join(args.src, pid)
        if not os.path.isdir(pdir):
            print(f"[p{pid}] no folder {pdir}, skipping")
            continue
        for name in sorted(os.listdir(pdir)):
            src = os.path.join(pdir, name)
            if not is_bag_dir(src):
                continue
            dst = os.path.join(args.dst, pid, name)
            if os.path.exists(dst):
                if not args.force:
                    print(f"[p{pid}] {name}: already extracted, skipping (use --force)")
                    continue
                shutil.rmtree(dst)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                keep, drop, n = strip_bag(src, dst)
            except Exception as e:  # e.g. unfinalized bag with no metadata.yaml
                failures.append((src, str(e)))
                print(f"[p{pid}] {name}: FAILED: {e}")
                if os.path.exists(dst):
                    shutil.rmtree(dst)
                continue
            print(f"[p{pid}] {name}: wrote {n} msgs")
            print(f"    kept:    {', '.join(sorted(t.name for t in keep))}")
            print(f"    dropped: {', '.join(sorted(t.name for t in drop)) or '(none)'}")

    if failures:
        print("\nFailed bags (if the error mentions metadata, the bag was not")
        print("finalized; run `ros2 bag reindex <bag_dir>` on it and retry):")
        for src, err in failures:
            print(f"  {src}: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
