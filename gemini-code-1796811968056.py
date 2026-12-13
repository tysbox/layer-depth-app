from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytoshop
from pytoshop.enums import BlendMode, ColorMode
from pytoshop.user import nested_layers


def save_16bit_psd_with_masks(
    rgb_16: np.ndarray,
    layers: List[Tuple[str, np.ndarray]],
    out_path: Path,
) -> None:
    """
    rgb_16: (H, W, 3) uint16
    layers: [(layer_name, alpha_f32_0_to_1), ...]
    各ターゲットを16-bitレイヤー＋マスク付きでPSD保存する。
    """
    h, w = rgb_16.shape[:2]
    psd_layers = []

    for name, alpha_f32 in layers:
        m = np.clip(np.asarray(alpha_f32, dtype=np.float32), 0.0, 1.0)
        mask_16 = (m * 65535.0).round().astype(np.uint16)

        r_ch = nested_layers.ChannelImageData(image=rgb_16[:, :, 0], compression=1)
        g_ch = nested_layers.ChannelImageData(image=rgb_16[:, :, 1], compression=1)
        b_ch = nested_layers.ChannelImageData(image=rgb_16[:, :, 2], compression=1)
        mask_ch = nested_layers.ChannelImageData(image=mask_16, compression=1)

        layer = nested_layers.Image(
            name=name,
            visible=True,
            opacity=255,
            blend_mode=BlendMode.normal,
            channels={0: r_ch, 1: g_ch, 2: b_ch},
            mask=nested_layers.Mask(
                top=0,
                left=0,
                bottom=h,
                right=w,
                background_color=0,
                channels={-2: mask_ch},
            ),
        )
        psd_layers.append(layer)

    psd_file = nested_layers.nested_layers_to_psd(
        psd_layers,
        color_mode=ColorMode.rgb,
        depth=16,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        psd_file.write(f)