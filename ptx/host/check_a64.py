"""Compare every encoded instruction with an independent disassembler.

    python host/check_a64.py <llvm-objdump>

The disassembler only verifies; nothing it produces enters the program.
"""
import os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def plain(text):
    """One spelling for numbers, spaces and branch targets."""
    text = re.sub(r"\s*(//|;).*", "", text).replace("\t", " ").strip()
    text = re.sub(r"\s+", " ", text)
    mask = (1 << 32) - 1 if re.match(r"mov w", text) else (1 << 64) - 1
    text = re.sub(r"(?<![\w.])#?(-?)(0x[0-9a-f]+|\d+)\b(?!s\b)", lambda m: "#" + str(int(m[1] + str(int(m[2], 0))) & mask), text)
    return text


def main(tool):
    ours, targets = [], {}
    pc = 0x140001000
    for line in open(os.path.join(HERE, "range.hex")):
        if line.startswith("# -- constants"):
            break
        m = re.match(r"# (\S+):  \((0x\w+)\)", line)
        if m:
            targets.setdefault(m[1], set()).add(int(m[2], 16) + 0x140000000)
        elif "  # " in line and not line.startswith("#"):
            ours.append((pc, line.split("  # ")[1].strip()))
            pc += 4
    exe = os.path.join(os.path.dirname(HERE), "build", "host", "range.exe")
    dis = subprocess.run([tool, "-d", "--no-show-raw-insn", exe], capture_output=True, text=True).stdout
    theirs = {int(m[1], 16): m[2] for m in re.finditer(r"^\s*([0-9a-f]+):\s+(.*)$", dis, re.M)}
    bad = jumps = 0
    for pc, text in ours:
        want, got = text, theirs.get(pc, "?")
        m = re.match(r"(.*?),? <(\S+)>$", want)
        if m:  # the target must carry the label we aimed at
            at = re.search(r"0x([0-9a-f]{9})", got) or re.search(r"#(-?0x[0-9a-f]+|-?\d+)$", got)
            address = int(at[1], 16) if at and at[0].startswith("0x") else pc + int(at[1], 0) if at else None
            same = plain(m[1]).split(" ")[0] == plain(got).split(" ")[0] and (m[2] not in targets or address in targets[m[2]])
            jumps += 1
        else:
            same = plain(want) == plain(got)
        if not same:
            bad += 1
            if bad < 30:
                print(f"{pc:#x}  ours: {want:40s} theirs: {got}")
    print(f"{len(ours)} instructions, {jumps} with targets, {bad} differ")
    return bad


if __name__ == "__main__":
    sys.exit(bool(main(sys.argv[1])))
