"""Measure visible HD draws in the real Tk viewer. Leave the viewer interactive."""
import ctypes
import json
import sys
import time
import tkinter as tk
from pathlib import Path
from statistics import mean, median

import live

ORBITAL = "--orbital" in sys.argv
OUT = Path(__file__).resolve().parent / ("orbital_results" if ORBITAL else "hd_results")


class TimedViewer(live.Viewer):
    def __init__(self, root):
        self.timestamps = []
        self.measuring = True
        self.expected = "HD"
        self.skip = 60
        super().__init__(root,orbital=ORBITAL)

    def draw(self):
        super().draw()
        if not self.measuring:
            return
        if self.paused or self.method!=self.expected or not self.selective or not self.root.winfo_ismapped():
            self.measuring = False
            return
        if self.total < self.skip:
            return
        self.timestamps.append(time.perf_counter())
        if len(self.timestamps)==601:
            self.measuring = False
            t = self.timestamps
            ms = [1000*(b-a) for a,b in zip(t,t[1:])]
            result = dict(frames=len(ms),fps=1000/mean(ms),mean_ms=mean(ms),
                          median_ms=median(ms),p95_ms=sorted(ms)[int(.95*len(ms))],
                          within_budget=sum(x<=1000/60 for x in ms),draw_size=self.draw_size,
                          native_size=list(self.frame.shape[1::-1]),ms=ms)
            OUT.mkdir(exist_ok=True)
            name = "live.json" if self.method=="HD" else "live_lite.json"
            (OUT/name).write_text(json.dumps(result,indent=2))
            if ORBITAL:
                return
            if self.method=="HD":
                self.timestamps.clear()
                self.skip = self.total+60
                self.expected = "HD Lite"
                self.measuring = True
                self.toggle_algorithm()
            else:
                self.method = list(live.MODES)[-1]
                self.toggle_algorithm()


if __name__=="__main__":
    ctypes.windll.user32.SetProcessDPIAware()
    ctypes.windll.winmm.timeBeginPeriod(1)
    try:
        root = tk.Tk()
        viewer = TimedViewer(root)
        root.mainloop()
        viewer.worker.join()
    finally:
        ctypes.windll.winmm.timeEndPeriod(1)
