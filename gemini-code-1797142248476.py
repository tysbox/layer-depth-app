def encode_depth_exr_bytes(
    depth_f32: np.ndarray,
    alpha_f32: Optional[np.ndarray] = None,
    bit_depth: int = 32,
) -> Tuple[bytes, str]:
    """
    (H, W) float32 [0.0, 1.0] のデプスマップを Linear EXR バイト列へエンコードする。
    - alpha_f32=None: 3ch RGB (H, W, 3) float32 (Blender / Vathography App 互換)
    - alpha_f32指定時: 4ch RGBA (H, W, 4) float32 (透過デプスレイヤー用)
    - bit_depth: 32 (float32) または 16 (half-float)
    """
    d = np.clip(np.asarray(depth_f32, dtype=np.float32), np.float32(0.0), np.float32(1.0))
    rgb_f32 = np.repeat(d[:, :, None], 3, axis=2).astype(np.float32)

    if alpha_f32 is not None:
        a = np.clip(np.asarray(alpha_f32, dtype=np.float32), np.float32(0.0), np.float32(1.0))
        if a.shape != d.shape:
            a = cv2.resize(a, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        img_f32 = np.dstack([rgb_f32, a]).astype(np.float32)
    else:
        img_f32 = rgb_f32

    exr_type = (
        int(cv2.IMWRITE_EXR_TYPE_HALF) if bit_depth == 16 else int(cv2.IMWRITE_EXR_TYPE_FLOAT)
    )
    params = [
        int(cv2.IMWRITE_EXR_TYPE), exr_type,
        int(cv2.IMWRITE_EXR_COMPRESSION), int(cv2.IMWRITE_EXR_COMPRESSION_ZIP),
    ]
    ok, enc = cv2.imencode(".exr", img_f32, params)
    if not ok:
        raise RuntimeError(
            "EXRエンコードに失敗しました。import cv2 より前に "
            "os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1' が設定されているか確認してください。"
        )
    return enc.tobytes(), ".exr"