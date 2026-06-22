# megamesh

megamesh is a Rust desktop tool for material and environment workflows. The
current version focuses on generating image-based lighting textures from
equirectangular HDR panoramas.

It loads `.hdr`, `.exr`, and other image formats supported by the Rust `image`
crate, then writes cubemap textures as uncompressed KTX2 files. Filtered outputs
can also include PNG lookup tables.

## Features

- Native Rust application built with `egui` and `eframe`
- GPU sampling backend built on `wgpu`
- In-tree Rust KTX2 writer for uncompressed cubemaps
- Test-only KTX2 validation using the `ktx2` parser crate
- Unfiltered, Lambertian, GGX, and Charlie output modes
- Automatic output naming for multi-output jobs

## Roadmap

- Render `.exr` backgrounds directly in the viewport
- Add an interactive PBR material sphere preview inside the HDR environment
- Expand beyond IBL texture generation into broader material inspection and
  environment authoring workflows
- CLI

## Build

```sh
cargo run --release
```

## Test

```sh
cargo test
cargo clippy --all-targets --all-features
```

The test suite includes KTX2 container validation and a small `wgpu` compute
smoke test.

## License

This project is released under the Unlicense. See `LICENSE` for details.
