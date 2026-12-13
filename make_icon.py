from PIL import Image, ImageDraw

S = 1024

# ---- 背景：朱色→オレンジのグラデーション角丸 ----
grad = Image.new("RGB", (S, S))
gd = ImageDraw.Draw(grad)
for y in range(S):
    t = y / S
    gd.line([(0, y), (S, y)],
            fill=(int(226 - 25 * t), int(74 + 45 * t), int(46 - 12 * t)))

mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=225, fill=255)

img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
img.paste(grad, (0, 0), mask)


def make_card(w, h, color, radius=52):
    c = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dc = ImageDraw.Draw(c)
    dc.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=color)
    return c, dc


CW, CH = 470, 600

# 奥：緑（樹木レイヤー）
back, db = make_card(CW, CH, (34, 130, 96, 255))
db.polygon([(40, 500), (170, 260), (300, 500)], fill=(24, 100, 72, 255))
db.polygon([(200, 500), (330, 320), (430, 500)], fill=(20, 112, 82, 255))
back = back.rotate(-14, expand=True, resample=Image.BICUBIC)

# 中：青（水面レイヤー）
mid, dm = make_card(CW, CH, (74, 150, 214, 255))
for i in range(4):
    yy = 160 + i * 110
    dm.arc([50, yy, CW - 50, yy + 120], 200, 340, fill=(160, 205, 240, 255), width=20)
mid = mid.rotate(-3, expand=True, resample=Image.BICUBIC)

# 前：生成り（砂紋・景石レイヤー）
front, df = make_card(CW, CH, (246, 239, 222, 255))
df.ellipse([CW - 175, 55, CW - 55, 175], fill=(226, 88, 52, 255))          # 陽
df.ellipse([70, 330, 290, 480], fill=(126, 122, 110, 255))                 # 景石
for i in range(3):
    yy = 470 + i * 42
    df.arc([50, yy, CW - 50, yy + 80], 200, 340, fill=(206, 186, 152, 255), width=13)  # 砂紋
front = front.rotate(8, expand=True, resample=Image.BICUBIC)

# 扇状に重ねて配置（中心基準）
CX, CY = S // 2, S // 2 + 10
img.alpha_composite(back, (CX - back.width // 2 - 55, CY - back.height // 2 - 40))
img.alpha_composite(mid, (CX - mid.width // 2 - 10, CY - mid.height // 2 - 15))
img.alpha_composite(front, (CX - front.width // 2 + 45, CY - front.height // 2 + 15))

img.save("/tmp/genlayer_icon.png")
print("icon saved")
