"""Read the shader clock from inside the GPU: cycles over nanoseconds."""
import os, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from cudart import *

PTX = """.version 9.0
.target sm_121
.address_size 64
.visible .entry clock(.param .u64 out,.param .u64 span){
  .reg .u64 %r<12>; .reg .pred %p;
  ld.param.u64 %r0,[out]; ld.param.u64 %r1,[span]; cvta.to.global.u64 %r0,%r0;
  mov.u64 %r2,%globaltimer; mov.u64 %r3,%clock64;
again:
  mov.u64 %r4,%globaltimer; mov.u64 %r5,%clock64; sub.u64 %r6,%r4,%r2; setp.lo.u64 %p,%r6,%r1;
  @%p bra again;
  sub.u64 %r7,%r5,%r3; st.global.u64 [%r0],%r7; st.global.u64 [%r0+8],%r6; ret;
}
"""


class Clock:
    def __init__(self, cu):
        path = os.path.join(tempfile.gettempdir(), "clock.ptx")
        open(path, "w").write(PTX)
        subprocess.run(["ptxas", "-arch=sm_121", path, "-o", path[:-4] + ".cubin"], check=True)
        self.cu, self.f, self.out = cu, cu.function(cu.module(path[:-4] + ".cubin"), "clock"), cu.alloc(16)

    def mhz(self, microseconds=200):
        self.cu.launch(self.f, (1, 1, 1), (1, 1, 1), struct.pack("<QQ", self.out, microseconds * 1000))
        self.cu.sync()
        c, n = self.cu.get(self.out, 16, np.uint64)
        return 1000 * int(c) / int(n)


if __name__ == "__main__":
    k = Clock(Cuda())
    import time
    for _ in range(int(sys.argv[1]) if sys.argv[1:] else 10):
        print(f"{k.mhz(20000):.0f} MHz")
        time.sleep(.2)
