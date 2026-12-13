from PIL import Image, ImageDraw

S = 1024

# ---- 背景：ダークチャコール→スレートのグラデーション角丸 ----
grad = Image.new("RGB", (S, S))
gd = ImageDraw.Draw(grad)
for y in range(S):
    t = y / S
    gd.line([(0, y), (S, y)],
            fill=(int(52 + 18 * t), int(56 + 20 * t), int(66 + 22 * t)))

mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=225, fill=255)

img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
img.paste(grad, (0, 0), mask)
d = ImageDraw.Draw(img)

# ---- カメラボディ（シルバー） ----
BODY = [132, 330, 892, 830]
d.rounded_rectangle(BODY, radius=70, fill=(232, 234, 238))
# ボディ上端のダイヤル/シャッターボタン
d.rounded_rectangle([250, 280, 470, 360], radius=36, fill=(198, 202, 210))   # プリズム
d.rounded_rectangle([700, 270, 800, 330], radius=22, fill=(226, 120, 60))    # シャッター
d.rounded_rectangle([520, 300, 660, 345], radius=20, fill=(160, 164, 172))   # ホットシュー

# ---- レンズ ----
cx, cy = 512, 585
d.ellipse([cx - 210, cy - 210, cx + 210, cy + 210], fill=(60, 62, 70))       # 外枠
d.ellipse([cx - 172, cy - 172, cx + 172, cy + 172], fill=(26, 28, 34))       # 鏡筒
d.ellipse([cx - 130, cy - 130, cx + 130, cy + 130], fill=(70, 120, 170))     # 前玉（青）
d.ellipse([cx - 78, cy - 78, cx + 78, cy + 78], fill=(22, 52, 92))           # 内側
d.ellipse([cx - 34, cy - 34, cx + 34, cy + 34], fill=(120, 180, 235))        # 反射ハイライト
d.ellipse([cx - 150, cy - 150, cx - 70, cy - 70], fill=(150, 200, 245))      # 斜光ハイライト

# ---- RAWバッジ（オレンジ丸＋RAW） ----
d.ellipse([688, 560, 856, 728], fill=(230, 90, 40))
font = None
for fp in ["/System/Library/Fonts/Supplemental/Arial Bold.ttf",
           "/System/Library/Fonts/Helvetica.ttc"]:
    try:
        from PIL import ImageFont
        font = ImageFont.truetype(fp, 76)
        break
    except Exception:
        pass
if font:
    d.text((772, 644), "RAW", font=font, anchor="mm", fill=(255, 250, 244))

img.save("/tmp/greycard_icon.png")
print("icon saved")
