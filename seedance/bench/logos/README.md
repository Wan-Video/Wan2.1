# Logo assets

Drop official vendor logos here as `<key>.svg` and the benchmark charts pick
them up automatically — they are scaled and centred into the tile, replacing
the built-in monogram.

Keys used by the shipped result files:

| key | model |
|---|---|
| `seedance` | Seedance (this package / ByteDance Seedance) |
| `wan` | Wan 2.1 / 2.2 / 2.6 |
| `sora` | Sora |
| `veo` | Veo |
| `kling` | Kling |
| `runway` | Runway |
| `pika` | Pika |
| `luma` | Luma / Dream Machine |
| `hunyuan` | HunyuanVideo |
| `cogvideo` | CogVideoX |
| `ltx` | LTX-Video |
| `mochi` | Mochi |
| `svd` | Stable Video Diffusion |
| `opensora` | Open-Sora |
| `videopoet` | VideoPoet |

The marks in this directory were fetched by:

```bash
python -m seedance.bench.fetch_logos        # all of them
python -m seedance.bench.fetch_logos --list # see the manifest and sources
```

They come from lobe-icons (MIT) and Simple Icons (CC0-1.0); **each mark remains
the trademark of its owner** — see [NOTICE.md](NOTICE.md) for the per-file
attribution. Deleting any file is safe: that key falls back to a built-in
monogram. To add or replace one by hand, drop in `<key>.svg` and re-run:

```bash
python -m seedance.bench.make_charts
```
