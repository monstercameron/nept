"""Turn the reviewed machine code back into a program: python host/build.py"""
import os
from a64 import from_hex

HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    out = os.path.join(os.path.dirname(HERE), "build", "host", "range.exe")
    data = from_hex(open(os.path.join(HERE, "range.hex")).read())
    same = os.path.exists(out) and open(out, "rb").read() == data
    if not same:
        open(out, "wb").write(data)
    print(f"range.exe {len(data)} bytes{', unchanged' if same else ''}")
