"""Orbital prediction demo. --measure runs a timed comparison and exits."""
import ctypes
import json
import sys
import time
import tkinter as tk
import traceback

from live import Viewer, SUBSTEPS, MODES, LOG

NAMES = {"HD":"HD","Neural 90% predicted":"neural10","Neural 75% predicted":"neural4",
         "Frozen 90% predicted":"frozen10","Fixed 90% predicted":"fixed10",
         "Fixed 75% predicted":"fixed4","Neural 50% predicted":"neural2",
         "Fixed 50% predicted":"fixed2"}
ORDER = ("HD","Neural 75% predicted","Neural 90% predicted",
         "Neural 90% predicted","Neural 75% predicted","HD")


def render_loop(requests,results,orbital,*,names=NAMES,builder=None):
    try:
        import torch
        from predict_bench import job
        with torch.no_grad():
            cache = {}
            active = None
            while (request:=requests.get()) is not None:
                tick,choice = request
                name = choice[1]
                if name not in cache:
                    if builder is None:
                        cache[name] = job(names[name],False,substeps=SUBSTEPS,bgr=True)
                    else:
                        cache[name] = builder(names[name],substeps=SUBSTEPS,bgr=True)
                render,_,scene,idx,_,draw,_ = cache[name]
                if name!=active:
                    draw.reset()
                    active = name
                rgb = render(tick)
                results.put((tick,choice,rgb,idx.size.item()/scene.hits.numel()))
    except Exception:
        report = traceback.format_exc()
        LOG.write_text(report,encoding="utf-8")
        results.put(report)


class PredictionViewer(Viewer):
    def __init__(self,root,measure):
        self.measuring = measure
        self.block = 0
        self.times = []
        self.blocks = []
        self.skip = 60
        super().__init__(root,orbital=True,worker=render_loop)
        self.modes = {key:MODES["HD"] for key in NAMES}
        self.mode.configure(state="disabled",text="Selective")
        root.unbind("<m>")
        root.unbind("<M>")
        if measure:
            self.algorithm.configure(state="disabled")
            self.play.configure(state="disabled")
            for key in ("<a>","<A>","<space>"):
                root.unbind(key)

    def draw(self):
        super().draw()
        if not self.measuring:
            return
        if self.total<self.skip or not self.root.winfo_ismapped():
            self.times.clear()
            return
        self.times.append(time.perf_counter())
        if len(self.times)<301:
            return
        from hd_bench import stats
        from predict_train import TEN
        ms = [1000*(b-a) for a,b in zip(self.times,self.times[1:])]
        self.blocks.append(dict(mode=self.method,ms=ms,draw_size=self.draw_size,
                                native_size=list(self.frame.shape[1::-1])))
        print(self.method,stats(ms),flush=True)
        self.block+=1
        if self.block==len(ORDER):
            self.measuring = False
            summary = {name:stats([v for b in self.blocks if b["mode"]==name for v in b["ms"]])
                       for name in dict.fromkeys(ORDER)}
            (TEN/"live.json").write_text(json.dumps(dict(summary=summary,blocks=self.blocks),indent=2))
            self.root.after_idle(self.close)
            return
        self.skip = self.total+61
        self.times.clear()
        while self.method!=ORDER[self.block]:
            self.toggle_algorithm()


if __name__=="__main__":
    ctypes.windll.user32.SetProcessDPIAware()
    ctypes.windll.winmm.timeBeginPeriod(1)
    try:
        root = tk.Tk()
        view = PredictionViewer(root,"--measure" in sys.argv)
        root.mainloop()
        view.worker.join()
    finally:
        ctypes.windll.winmm.timeEndPeriod(1)
