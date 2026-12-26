"""Native NePT viewer. Tk owns the window and one worker owns the CUDA graphs."""
import ctypes
import queue
import struct
import sys
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path

from PIL import Image, ImageTk

SUBSTEPS = 8
MODES = {"HD": ((1920,1080),256), "HD Lite": ((1920,1080),256),
         "Fast": (768, 256), "Temporal": (768, 256), "Adaptive": (768, 256),
         "Refined": (384, 256), "Original": (384, 128)}
BAY_MODES = {k:MODES["HD"] for k in ("HD","Panels","HD Lite","Fixed rays","No nets")}
BACKGROUND = "#10151c"
ACCENT = "#72e5bf"
TEXT = "#edf3fa"
MUTED = "#adbbca"
LOG = Path(__file__).with_name("live-error.log")


def fit_frame(width, height, available_width, available_height):
    scale = min(available_width/width, available_height/height)
    return max(1,round(width*scale)), max(1,round(height*scale))


def paint_windows(view, frame, size):
    """Draw packed BGR directly from host memory, preserving the camera aspect."""
    user = ctypes.windll.user32
    gdi = ctypes.windll.gdi32
    hwnd = ctypes.c_void_p(view.winfo_id())
    user.GetDC.restype = ctypes.c_void_p
    dc = ctypes.c_void_p(user.GetDC(hwnd))
    if not dc:
        return
    try:
        h, w = frame.shape[:2]
        # A negative DIB height selects top-down rows. All widths are DWORD aligned.
        assert frame.flags.c_contiguous and w%4==0
        header = struct.pack("<IiiHH6I", 40, w, -h, 1, 24, 0, 0, 0, 0, 0, 0)
        dw, dh = size
        x = (view.winfo_width() - dw) // 2
        y = (view.winfo_height() - dh) // 2
        gdi.SetStretchBltMode(dc, 4)  # HALFTONE
        gdi.SetBrushOrgEx(dc, 0, 0, None)
        gdi.StretchDIBits(dc, x, y, dw, dh, 0, 0, w, h,
                          ctypes.c_void_p(frame.ctypes.data), header, 0, 0x00CC0020)
    finally:
        user.ReleaseDC(hwnd, dc)


def render_loop(requests, results, orbital=False):
    try:
        import torch
        from moving_objects import Cornell, capture, make_lamp, network, pose, solve
        from selective import PathIndex, compile_index
        from motion_model import load, prepare
        from adaptive import camera, compile_view
        from reconstruct import Reconstruction, compile_kernels
        from shape_runtime import ShapeCamera, SELECTED
        from hd_camera import HDCamera

        with torch.no_grad():
            model = network()
            if orbital:
                from orbital import Bay, flight, kernel, panel_kernel
            scene = Bay() if orbital else Cornell(8, 1024)
            scene.setup()
            index = scene.index() if orbital else PathIndex(scene, compile_index(), [0, 1, 2, 3])
            lamp = scene.lamp() if orbital else make_lamp(scene)
            initial = list(solve(scene.transport, scene.rho, scene.e, model, 6))[-1]
            coefficients = prepare(load(), scene.rho)
            if orbital:
                plain = list(solve(scene.transport, scene.rho, scene.e, "uniform", 6))[-1]
                cameras = {k:HDCamera(scene, int(k=="HD Lite"),
                            factory=panel_kernel if k=="Panels" else kernel,
                            policy="fixed" if k in ("Fixed rays","No nets") else SELECTED)
                           for k in BAY_MODES}
            else:
                draw = camera(scene, compile_view(), 32)
                cameras = {"HD": HDCamera(scene), "HD Lite": HDCamera(scene,1),
                           "Fast": ShapeCamera(scene, SELECTED),
                           "Temporal": Reconstruction(scene, compile_kernels()), "Adaptive": draw,
                           "Refined": draw, "Original": None}
            graphs = {
                (selective, name): capture(
                    scene, model, lamp, spp, "all", plain if name=="No nets" else initial,
                    update, size=size, substeps=SUBSTEPS, pose_fn=flight if orbital else pose,
                    coefficients=(1.,0.,.8) if name=="No nets" else
                                 coefficients if name != "Original" else None,
                    camera=cameras[name], bgr=sys.platform=="win32")
                for selective, update in [(False, None), (True, index.update)]
                for name, (size, spp) in (BAY_MODES if orbital else MODES).items()
            }
            for item in cameras.values():
                if isinstance(item, Reconstruction):
                    item.reset()
            active = (True, "HD")
            while (request := requests.get()) is not None:
                tick, choice = request
                render, history = graphs[choice]
                if active != choice:
                    next_camera = cameras[choice[1]]
                    if isinstance(next_camera, Reconstruction) and active[1] != choice[1]:
                        next_camera.reset()
                    # Both graphs write the same geometry cache. The selective
                    # index must resume from the last pose the full graph drew.
                    previous, last = graphs[active]
                    reset_solver = ("No nets" in (choice[1],active[1]) and choice[1]!=active[1])
                    if reset_solver:
                        last = plain if choice[1]=="No nets" else initial
                    history.copy_(last)
                    if render.older is not None:
                        render.older.copy_(last if reset_solver or previous.older is None else previous.older)
                    index.prev.copy_(scene.balls)
                    active = choice
                rgb = render(tick)
                fraction = index.size.item() / scene.hits.numel() if active[0] else 1.0
                results.put((tick, active, rgb, fraction))
    except Exception:
        report = traceback.format_exc()
        results.put(report)
        LOG.write_text(report, encoding="utf-8")


class Viewer:
    def __init__(self, root, orbital=False, *, worker=render_loop):
        self.scene_name = "Orbital bay" if orbital else "Cornell box"
        self.modes = BAY_MODES if orbital else MODES
        self.root = root
        root.configure(bg=BACKGROUND)
        root.title("NePT  |  Starting CUDA")
        scale = root.winfo_fpixels("1i") / 96
        pad = round(14 * scale)
        width = int(min(1920+2*pad, root.winfo_screenheight() * 1.38,
                        root.winfo_screenwidth() * .91))
        height = round((width-2*pad)*9/16+110*scale)
        root.geometry(f"{width}x{height}+{(root.winfo_screenwidth()-width)//2}"
                      f"+{max(0, (root.winfo_screenheight()-height)//2-24)}")
        root.minsize(round(520 * scale), round(350 * scale))

        def bar(side):
            row = tk.Frame(root, bg=BACKGROUND)
            row.pack(side=side, fill="x", padx=pad, pady=pad//2)
            return row

        header = bar("top")
        tk.Label(header, text="NePT", font=("Segoe UI", 16, "bold"), fg=TEXT,
                 bg=BACKGROUND).pack(side="left")
        self.info = tk.Label(header, text=f"{self.scene_name}   /   1920 × 1080   /   32–256 spp",
                             font=("Segoe UI", 10), fg=MUTED, bg=BACKGROUND)
        self.info.pack(side="left", padx=pad)
        self.rate = tk.Label(header, font=("Consolas", 13, "bold"), fg=ACCENT, bg=BACKGROUND)
        self.rate.pack(side="right")
        controls = bar("bottom")

        def button(label, action):
            control = tk.Button(controls, text=label, command=action, font=("Segoe UI", 10),
                                relief="flat", bd=0, bg="#253446", fg=TEXT,
                                activebackground="#39516a", activeforeground=TEXT,
                                cursor="hand2", padx=pad//2, pady=pad//3, takefocus=False)
            control.pack(side="left", padx=(0, pad//2))
            return control

        self.play = button("Pause  [Space]", self.toggle_play)
        self.mode = button("Selective  [M]", self.toggle_mode)
        self.algorithm = button("HD  [A]", self.toggle_algorithm)
        self.paths = tk.Label(controls, font=("Segoe UI", 10), fg=MUTED, bg=BACKGROUND)
        self.paths.pack(side="right")
        self.view = tk.Label(root, text="Preparing the CUDA renderer…",
                             font=("Segoe UI", 12), bg="#090d12", fg=MUTED, bd=0)
        self.view.pack(fill="both", expand=True, padx=pad)
        # Measure the actual widget chrome at this DPI. Avoid resampling
        # a full-HD image by a few pixels on a large desktop.
        root.update_idletasks()
        target = round(self.view.winfo_width()*9/16)
        height += target-self.view.winfo_height()
        root.geometry(f"{width}x{height}")
        self.view.bind("<Configure>", self.resize)
        self.view.bind("<Expose>", self.resize)
        root.bind("<space>", self.toggle_play)
        root.bind("<m>", self.toggle_mode)
        root.bind("<M>", self.toggle_mode)
        root.bind("<a>", self.toggle_algorithm)
        root.bind("<A>", self.toggle_algorithm)
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.requests = queue.SimpleQueue()
        self.results = queue.SimpleQueue()
        self.selective = True
        self.method = "HD"
        self.paused = self.busy = False
        self.frame = self.last_time = self.start = None
        self.elapsed = self.count = self.total = 0
        self.draw_size = None
        self.worker = threading.Thread(target=worker, args=(self.requests, self.results, orbital))
        self.worker.start()
        self.poll()

    def resize(self, event):
        if self.frame is not None and self.paused:
            self.root.after_idle(self.draw)

    def draw(self):
        h, w = self.frame.shape[:2]
        size = fit_frame(w, h, self.view.winfo_width(), self.view.winfo_height())
        if sys.platform == "win32":
            if self.draw_size != size:
                self.draw_size = size
                self.view.configure(bg="#090d12")
                self.view.update_idletasks()
            paint_windows(self.view, self.frame, size)
            return
        image = Image.fromarray(self.frame).resize(size, Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(image)
        self.view.configure(image=self.photo)

    def toggle_play(self, event=None):
        self.paused = not self.paused
        self.play.configure(text="Resume  [Space]" if self.paused else "Pause  [Space]")
        self.rate.configure(text="Paused" if self.paused else "")
        self.last_time = self.start = None
        if self.paused:
            self.root.title("NePT  |  Paused")
        return "break"

    def toggle_mode(self, event=None):
        self.selective = not self.selective
        self.mode.configure(text="Selective  [M]" if self.selective else "Full rebuild  [M]")
        self.start = None
        return "break"

    def toggle_algorithm(self, event=None):
        names = list(self.modes)
        self.method = names[(names.index(self.method)+1) % len(names)]
        self.algorithm.configure(text=f"{self.method}  [A]")
        size, spp = self.modes[self.method]
        width, height = size if isinstance(size,tuple) else (size,size)
        samples = "32–128" if self.method=="HD Lite" else "32–256" if spp == 256 else "128"
        self.info.configure(text=f"{self.scene_name}   /   {width} × {height}   /   {samples} spp")
        self.start = None
        return "break"

    def poll(self):
        if self.paused or not self.root.winfo_ismapped():
            self.last_time = self.start = None
            self.root.after(30, self.poll)
            return
        try:
            # Win32 timers can quantize a 1 ms Tk callback to a full display
            # interval. Once running, let the GPU wake us as soon as it finishes.
            result = self.results.get(timeout=.010 if self.total else 0)
        except queue.Empty:
            result = None
        if isinstance(result, str):
            self.view.configure(image="", text=result.strip().splitlines()[-1] +
                                "\n\nSee live-error.log in NePT.", wraplength=self.view.winfo_width()-30)
            self.root.title("NePT  |  Renderer error")
            return
        now = time.perf_counter()
        if result is not None:
            self.busy = False
        if not self.busy:
            if self.last_time is not None:
                self.elapsed += now - self.last_time
            # Exclude initial compilation and pauses from the simulation clock.
            self.last_time = now if result is not None else None
            tick = round(self.elapsed * 30 * SUBSTEPS)
            self.requests.put((tick, (self.selective, self.method)))
            self.busy = True
        if result is not None:
            tick, choice, rgb, fraction = result
            if self.frame is None:
                self.view.configure(text="")
            self.frame = rgb
            self.draw()
            self.total += 1
            now = time.perf_counter()
            if choice == (self.selective, self.method) and (self.start is None or now-self.start >= 1):
                name = "Selective" if self.selective else "Full rebuild"
                name += "  |  " + self.method
                fps = f"{self.count / (now-self.start):.1f} FPS" if self.start else "Live"
                self.root.title(f"NePT  |  {name}  |  {fps}  |  Frame {self.total}")
                self.rate.configure(text=fps)
                self.paths.configure(text=f"{fraction:.1%} of paths retraced")
                self.start, self.count = now, 0
            self.count += 1
        if self.total:
            self.root.after_idle(self.root.after, 0, self.poll)
        else:
            self.root.after(20, self.poll)

    def close(self):
        self.requests.put(None)
        self.root.destroy()


if __name__ == "__main__":
    if sys.platform == "win32":
        ctypes.windll.user32.SetProcessDPIAware()
        ctypes.windll.winmm.timeBeginPeriod(1)
    try:
        window = tk.Tk()
        viewer = Viewer(window, orbital="--orbital" in sys.argv)
        window.mainloop()
        viewer.worker.join()
    finally:
        if sys.platform == "win32":
            ctypes.windll.winmm.timeEndPeriod(1)
