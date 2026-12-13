import ast
import io

import numpy as np
import pytoshop
from pytoshop import layers as psd_layers_mod
from pytoshop.enums import BlendMode, ColorMode
from pytoshop.user import nested_layers

ast.parse(open("app.py").read())
print("syntax OK")

h, w = 64, 96
rgb16 = (np.random.rand(h, w, 3) * 65535).astype(np.uint16)
alpha1 = np.zeros((h, w), dtype=np.float32)
alpha1[:32] = 1.0
alpha2 = np.zeros((h, w), dtype=np.float32)
alpha2[32:] = 1.0
layers = [("01_stones", alpha1), ("02_sand", alpha2)]

# 1) RGBレイヤーのみでPSDを構築
psd_layer_objs = []
mask_by_name = {}
for name, a in layers:
    m16 = (np.clip(a, 0, 1) * 65535.0).round().astype(np.uint16)
    mask_by_name[name] = m16
    psd_layer_objs.append(nested_layers.Image(
        name=name,
        visible=True,
        opacity=255,
        blend_mode=BlendMode.normal,
        top=0,
        left=0,
        bottom=h,
        right=w,
        channels={
            0: rgb16[:, :, 0],
            1: rgb16[:, :, 1],
            2: rgb16[:, :, 2],
            -1: np.full((h, w), 65535, dtype=np.uint16),  # 透明度=全面不透明（自動挿入の-1スカラーによるuint16オーバーフロー回避）
        },
    ))

psd = nested_layers.nested_layers_to_psd(psd_layer_objs, color_mode=ColorMode.rgb, depth=16, compression=0)  # raw（packbits C拡張不要）

# 2) レイヤーマスクを後付け（-2チャンネル＋LayerMask）
records = psd.layer_and_mask_info.layer_info.layer_records
print("records:", [r.name for r in records])
for rec in records:
    if rec.name in mask_by_name:
        rec.channels[-2] = psd_layers_mod.ChannelImageData(
            image=mask_by_name[rec.name], compression=0)
        rec.mask = psd_layers_mod.LayerMask(
            top=0, left=0, bottom=h, right=w, default_color=255)

buf = io.BytesIO()
psd.write(buf)
data = buf.getvalue()
print("PSD bytes:", len(data), "magic:", data[:4])

buf.seek(0)
re = pytoshop.read(buf)
print("readback depth:", re.depth)  # PsdFileはHeaderを継承
recs = re.layer_and_mask_info.layer_info.layer_records
for rec in recs:
    has_mask = rec.mask is not None and rec.mask.total_length(re) > 4
    print(" -", rec.name, "channels:", list(rec.channels.keys()), "mask:", has_mask)
print("PSD write/read OK")
