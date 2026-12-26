"""Random training rooms and three fixed test scenes that training never sees."""
import random

import numpy as np

from native import Scene


def fill(dst, v):
    for i, a in enumerate(v):
        dst[i] = float(a)


def camera(s, eye, at, fov):
    eye, at = np.array(eye, float), np.array(at, float)
    f = at-eye
    f /= np.linalg.norm(f)
    r = np.cross([0, 1, 0], f)
    r /= np.linalg.norm(r)
    u, k = np.cross(f, r), np.tan(np.radians(fov)/2)
    for name, v in (("eye", eye), ("right", r*k), ("up", u*k), ("fwd", f)):
        fill(getattr(s, name), v)


def make(walls, checks, lamps, boxes, balls, cam, depth=4):
    s = Scene()
    s.nbox, s.nball, s.nlamp, s.depth = len(boxes), len(balls), len(lamps), depth
    for i in range(6):
        fill(s.wall[i], walls[i])
        s.check[i] = checks[i]
    for d, (x, z, sx, sz, rgb) in zip(s.lamp, lamps):
        d.x, d.z, d.sx, d.sz = x, z, sx, sz
        fill(d.rgb, rgb)
    for d, (lo, hi, rgb, check) in zip(s.box, boxes):
        fill(d.lo, lo)
        fill(d.hi, hi)
        fill(d.rgb, rgb)
        d.check = check
    for d, (c, r, rgb, check) in zip(s.ball, balls):
        fill(d.c, c)
        fill(d.rgb, rgb)
        d.r, d.check = r, check
    camera(s, *cam)
    return s


def room(seed):
    """A random room. Seeds below 1000 are for training, 1000 up for testing."""
    r = random.Random(seed)
    u = r.uniform

    def color():
        b = u(.25, .88)
        return [b*u(.35, 1) for _ in range(3)]

    def check():
        return r.choice((0, 0, 0, 6, 12))

    walls = [color() if r.random() < .5 else [u(.5, .88)]*3 for _ in range(6)]
    lamps = []
    for _ in range(r.choice((1, 1, 2))):
        sx, sz = u(.05, .4), u(.05, .4)
        power = u(1.5, 4)/(sx*sz)**.8
        tint = u(.7, 1)
        lamps.append((u(.03, .97-sx), u(.03, .97-sz), sx, sz, [power, power*(.5+.5*tint), power*tint]))
    eye = [u(.15, .85), u(.3, .75), .03]
    boxes = []
    for _ in range(r.randint(3, 9)):
        kind = r.random()
        w, d, h = u(.05, .4), u(.05, .35), u(.05, .7)
        x, z = u(0, 1-w), u(.2, 1-d)
        y = 0. if kind < .6 else u(.1, .98-h)              # standing or floating
        if kind > .85:                                      # partition with a gap beside it
            x, w, d, h, y = r.choice((0., .45)), .55, .05, u(.6, .97), 0.
        boxes.append(([x, y, z], [x+w, y+h, z+d], color(), check()))
    balls = []
    for _ in range(r.choice((0, 0, 1, 2))):
        q = u(.06, .18)
        balls.append(([u(q, 1-q), u(q, .8-q), u(.25+q, 1-q)], q, color(), 0))
    s = make(walls, [check() for _ in range(6)], lamps, boxes, balls,
             (eye, [u(.2, .8), u(.2, .6), 1.], u(50, 80)))
    if r.random() < .5:                                     # half the views are rotated 180 degrees in-plane
        for v in (s.right, s.up):
            fill(v, [-a for a in v])
    return s


def ninths(boxes, rgb, check=0):
    return [([v/9 for v in lo], [v/9 for v in hi], rgb, check) for lo, hi in boxes]


def doorway():
    """The repository's divided room, lit only from behind the partition."""
    plinths = [((1, 0, 1), (3, 3, 3)), ((6, 0, 2), (8, 2, 3)), ((1, 0, 6), (3, 5, 8)), ((4, 0, 6), (6, 3, 8))]
    wall = [((0, 0, 4), (3, 9, 5)), ((6, 0, 4), (9, 9, 5)), ((3, 6, 4), (6, 9, 5))]
    walls = [[.75, .22, .16], [.18, .5, .7], [.62, .58, .5], [.85]*3, [.8]*3, [.8, .78, .72]]
    return make(walls, [0, 0, 9, 0, 0, 0], [(.35, .66, .3, .2, [30., 27., 22.])],
                ninths(plinths, [.72, .66, .56])+ninths(wall, [.8, .8, .78]), [],
                ([.5, .56, .02], [.5, .42, 1.], 74))


def spheres():
    """Curved receivers, two small lamps and sharp overlapping shadows."""
    walls = [[.7, .3, .2], [.25, .6, .35], [.7]*3, [.85]*3, [.8]*3, [.75, .72, .8]]
    balls = [([.28, .16, .55], .16, [.8, .7, .3], 0), ([.62, .12, .4], .12, [.3, .5, .8], 0),
             ([.72, .5, .75], .15, [.75]*3, 0), ([.45, .33, .82], .1, [.8, .35, .3], 0)]
    boxes = [([.6, 0, .6], [.88, .34, .9], [.6]*3, 0), ([.35, 0, .74], [.55, .22, .92], [.7, .6, .5], 10)]
    return make(walls, [0, 0, 8, 0, 0, 0], [(.2, .35, .07, .07, [200., 180., 150.]),
                (.75, .5, .06, .06, [170., 190., 230.])], boxes, balls, ([.5, .5, .02], [.5, .32, 1.], 66))


def slats():
    """Thin slats under one lamp: dense shadow edges, the hardest gradients."""
    walls = [[.72]*3, [.72]*3, [.75, .7, .6], [.85]*3, [.8]*3, [.5, .62, .75]]
    boxes = [([.08+.085*i, .72, .25], [.08+.085*i+.04, .74, .95], [.6, .42, .25], 0) for i in range(10)]
    boxes += [([.2, 0, .5], [.42, .3, .72], [.75, .3, .25], 0), ([.62, 0, .6], [.8, .5, .8], [.7]*3, 0)]
    return make(walls, [0]*6, [(.42, .5, .12, .12, [110., 104., 92.])], boxes, [],
                ([.5, .5, .02], [.5, .3, 1.], 70))


TEST = dict(doorway=doorway, spheres=spheres, slats=slats)
