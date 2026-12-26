"""Generate the original four non-emissive screen prints for Range 20.

Run from the repository root with Pillow and numpy. The 16-pixel gutters
separate the enamel faces in the lower mip levels of the common spray mask.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H = 768, 1536
S = 3
PAPER = '#fff2cb'
INK = '#131e2c'
COLORS = [
    ('#f53620', '#aa1725', '#ff7846', PAPER),
    ('#ffc411', '#f4810b', '#ffe64b', INK),
    ('#05d290', '#007d73', '#42f3bd', INK),
    ('#1854f2', '#152a96', '#109bff', PAPER),
]

# Block numerals, cut corners and a compact lettering stencil.
stencil = {
    'A': '01110 10001 10001 11111 10001 10001 10001',
    'R': '11110 10001 10001 11110 10100 10010 10001',
    'N': '10001 11001 11001 10101 10011 10011 10001',
    'G': '01111 10000 10000 10111 10001 10001 01111',
    'E': '11111 10000 10000 11110 10000 10000 11111',
    '2': '11110 00001 00001 01110 10000 10000 11111',
    '0': '01110 10001 10001 10001 10001 10001 01110',
}


def plate(number):
    ground, shade, bright, paint = COLORS[number-1]
    img = Image.new('RGB', (W*S, H*S), ground)
    draw = ImageDraw.Draw(img)

    def polygon(color, *points):
        draw.polygon([(int(x*S), int(y*S)) for x, y in points], fill=color)

    def rect(x, y, w, h, color):
        draw.rectangle([x*S, y*S, (x+w)*S-1, (y+h)*S-1], fill=color)

    def circle(x, y, r, color):
        draw.ellipse([(x-r)*S, (y-r)*S, (x+r)*S, (y+r)*S], fill=color)

    def ring(x, y, r, color, thickness, start=0, end=360):
        draw.arc([(x-r)*S, (y-r)*S, (x+r)*S, (y+r)*S], start=start, end=end,
                 width=thickness*S, fill=color)

    def lettering(x, y, text, scale):
        for letter in text:
            if letter in stencil:
                for j, line in enumerate(stencil[letter].split()):
                    for i, mark in enumerate(line):
                        if mark == '1':
                            rect(x+i*scale, y+j*scale, scale, scale, paint)
            x += 7*scale

    # Each glyph is large enough to identify the bay from the firing line.
    def numeral(x, y, digit):
        def cut(c, *pts):
            polygon(c, *((x+a, y+b) for a,b in pts))
        if digit == 0:
            cut(paint, (0,28),(28,0),(96,0),(124,28),(124,182),(96,210),(28,210),(0,182))
            cut(ground, (43,43),(51,35),(73,35),(81,43),(81,167),(73,175),(51,175),(43,167))
        elif digit == 1:
            cut(paint,(3,31),(53,0),(91,0),(91,210),(45,210),(45,50),(3,74))
        elif digit in [2, 3]:
            cut(paint, (0,28),(28,0),(96,0),(124,28),(124,85),(101,105),(124,127),
                (124,182),(96,210),(28,210),(0,182),(0,148),(42,148),(42,166),(51,175),
                (72,175),(81,166),(81,131),(73,122),(37,122),(37,87),(73,87),
                (81,79),(81,43),(73,35),(51,35),(42,44),(42,63),(0,63))
            if digit == 2:
                rect(x,y+81,131,134,ground)
                cut(paint,(0,130),(81,77),(81,65),(124,65),(124,100),(44,151),(44,173),
                    (124,173),(124,210),(0,210))
        else:
            cut(paint, (0,123),(53,0),(96,0),(43,127),(78,127),(78,75),(117,75),
                (117,127),(134,127),(134,164),(117,164),(117,210),(76,210),
                (76,164),(0,164))

    # Bold, non-repeating wayfinding graphics leave large patches of saturated
    # pigment at each edge for the diffuse bounce experiment.
    if number == 1:
        for r,c in [(500,shade),(406,bright),(320,ground),(239,PAPER),(185,ground),(104,INK),(52,PAPER)]:
            circle(310,823,r,c)
        ring(310,823,378,shade,5)
        for i in range(12):
            ring(310,823,446,ground,39,i*30-1,i*30+1)
        rect(285,818,50,10,INK)
        rect(305,798,10,50,INK)
    elif number == 2:
        for i,c in enumerate([shade,INK,INK,bright]):
            y = 326+i*226
            polygon(c,(-55,y+330),(385,y),(820,y+330),(820,y+474),(385,y+144),(-55,y+474))
        for i in range(3):
            circle(384,520+i*226,10,INK)
    elif number == 3:
        for r,c in [(504,shade),(395,ground),(306,INK),(223,bright),(164,ground),(82,PAPER)]:
            polygon(c,(384,828-r),(384+r,828),(384,828+r),(384-r,828))
        rect(371,333,26,402,ground)
        rect(371,919,26,406,ground)
        rect(0,815,292,26,ground)
        rect(476,815,292,26,ground)
        circle(384,828,29,INK)
    else:
        for i in range(5):
            x=-474+i*198
            polygon([shade,shade,bright,bright,shade][i], (x,1300),(x+560,348),
                    (x+705,348),(x+145,1300))
        polygon(PAPER,(432,347),(92,901),(333,901),(199,1301),(671,708),(420,708),(678,347))
        polygon(INK,(671,708),(199,1301),(305,1243),(715,708))

    numeral(57,62,0)
    numeral(198,62,number)
    lettering(457,73,'RANGE', 7)
    lettering(603,141,'20',7)
    for i in range(4):
        x=458+62*i
        rect(x,239,49,24,paint if i<number else shade)
    rect(54,1376,660,6,paint)
    for i in range(45):
        rect(54+i*15,1381,3,35 if i%11==0 else 16,paint)
    for i in range(7):
        x=52+i*37
        polygon(paint,(x,1470),(x+21,1435),(x+42,1435),(x+21,1470))
    for x in (453,687):
        rect(x-12,1450,25,4,paint)
        rect(x-2,1439,4,25,paint)
    ring(570,1451,23,paint,5)
    circle(570,1451,6,paint)
    # Powder-coat wear, ink loss, press marks and a darkened rolled edge.
    rng = np.random.default_rng(700+number)
    for _ in range(850):
        x,y=rng.integers(0,[W,H])
        size=min(8,int(rng.exponential(1.1)+1))
        rect(int(x),int(y),size,1,shade)
    for x in [23,W-23]:
        for y in [23,H//2,H-23]:
            circle(x,y,12,shade)
            circle(x,y,10,INK)
            circle(x-1,y-2,7,'#9fa29b')
            rect(x-5,y-3,9,3,INK)
    full=np.asarray(img.resize((W,H),Image.Resampling.LANCZOS),np.float32)
    y,x=np.mgrid[:H,:W]
    edge=np.minimum(np.minimum(x,W-1-x),np.minimum(y,H-1-y))
    falloff=1-.28*np.exp(-edge/3.)+.13*np.exp(-((edge-6)/2)**2)
    grain=rng.normal(0,3.7,(H,W))
    grain+=rng.normal(0,1.1,(1,W))
    return np.clip(full*falloff[:,:,None]+grain[:,:,None],0,255).astype('uint8')


if __name__=='__main__':
    strips=[np.pad(plate(i),((16,16),(16,16),(0,0)),mode='edge') for i in range(1,5)]
    pic=Image.fromarray(np.concatenate(strips,axis=1))
    pic.save(Path('public/range/panels.jpg'),quality=93,subsampling=0,optimize=True)
