"""Compare orbital camera policies with the same ten-phase lighting solver."""
import ctypes
import tkinter as tk
from live import MODES,Viewer
from predict_live import render_loop


NAMES = {"HD":"current","Half · Bay":"half_local","Quarter · Bay":"guard_local",
         "Quarter + mirror · Bay":"quarter_local",
         "Half · Cornell":"half_safe","Quarter · Cornell":"guard_safe","Half · Fixed":"half_fixed",
         "Quarter · Fixed":"guard_fixed","Panels":"panels","Panels Lite":"lite"}


def worker(requests,results,orbital):
    from ray_bench import build
    render_loop(requests,results,orbital,names=NAMES,builder=build)


class RayViewer(Viewer):
    def __init__(self,root):
        super().__init__(root,orbital=True,worker=worker)
        self.modes = {key:MODES["HD"] for key in NAMES}
        self.mode.configure(state="disabled",text="90% lighting predicted")
        for key in ("<m>","<M>"):
            root.unbind(key)
        self.label_camera()

    def label_camera(self):
        self.info.configure(text="Orbital bay   /   1920 × 1080   /   camera comparison")

    def toggle_algorithm(self,event=None):
        super().toggle_algorithm(event)
        self.label_camera()
        return "break"


if __name__=="__main__":
    ctypes.windll.user32.SetProcessDPIAware()
    ctypes.windll.winmm.timeBeginPeriod(1)
    try:
        root = tk.Tk()
        viewer = RayViewer(root)
        root.mainloop()
        viewer.worker.join()
    finally:
        ctypes.windll.winmm.timeEndPeriod(1)
