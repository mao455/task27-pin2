"""Compare fixed and updated box centres for a recorded RGB interval."""
import argparse
import json
import sys
import zipfile

import cv2
import numpy as np

from probe import analyze_rgb, load_clip
from vision import VERSION


def compare(rgb, ticks):
    if len(rgb) < 2:
        raise ValueError("provide at least two frames")
    result = analyze_rgb(rgb, ticks)
    report = {"version": VERSION, "status": result["status"], "units": "px",
              "ticks": result["ticks"], "missing": result["missing"]}
    if result["status"] != "ok":
        report["reason"] = result["reason"]
        return report
    first, last = result["observations"][0], result["observations"][-1]
    b0 = np.array(first["ball"]["xy_px"])
    c0 = np.array(first["box"]["xy_px"])
    b1 = np.array(last["ball"]["xy_px"])
    hold = np.linalg.norm(b0 - c0) - np.linalg.norm(b1 - c0)
    report.update(hold_box_closing=round(float(hold), 2),
                  update_box_closing=result["metrics"]["closing"],
                  metrics=result["metrics"])
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("clip")
    try:
        print(json.dumps(compare(*load_clip(cli.parse_args().clip)), allow_nan=False))
    except (ValueError, OSError, TypeError, KeyError, zipfile.BadZipFile, cv2.error) as exc:
        print(json.dumps({"status": "unsupported", "reason": str(exc)}))
        sys.exit(2)
