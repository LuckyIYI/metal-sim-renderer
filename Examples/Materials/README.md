# Material Preview

Example CLI exercising PBR materials, textures, studio lighting, HQ ray tracing, and batched environments.

## Run

```sh
# Closed interior room with HQ ray tracing
swift run -c release material-preview --room --quality balanced --frames 16 --output /tmp/room.png

# The same room denoised with OIDN 3 instead of MetalFX (needs an M5-class GPU and macOS 26)
swift run -c release material-preview --room --denoiser oidn3 --frames 32 --output /tmp/room-oidn3.png

# Textured material (fetches CC0 Wood Table 001 from Poly Haven)
python3 Examples/Materials/fetch-example.py
swift run -c release material-preview \
  --base-color /tmp/metal-sim-renderer-example/wood_table_001_diff_1k.jpg \
  --roughness /tmp/metal-sim-renderer-example/wood_table_001_rough_1k.jpg \
  --normal /tmp/metal-sim-renderer-example/wood_table_001_nor_gl_1k.jpg --normal-gl \
  --output /tmp/material-hq.png

# Batched environments (Fast mode, 1–4096 copies)
swift run -c release material-preview --environments 128 --spacing 3 --frames 120 --output /tmp/environments.png
```

Useful flags: `--fast`, `--procedural`, `--asset path.obj`, `--area-light`, `--environment path.exr`, `--environment-srgb`, `--no-denoise`, `--denoiser metalfx|oidn3`.
