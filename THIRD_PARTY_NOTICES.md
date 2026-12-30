# Third-Party Notices & Asset Exclusions

This project is an original pure-Python / Blender 5.2.2 LTS implementation inspired by classic real-time heightfield water and projected caustics techniques. No TypeScript, WGSL, Node.js, or bundled media assets from external demos are copied into this repository.

## Algorithmic References

1. **Evan Wallace — WebGL Water (`evanw/webgl-water`)**
   - Notice: `Copyright 2011 Evan Wallace`
   - License: MIT License
   - Role: Conceptual reference for the 2D finite-difference wave equation and ray-refracted caustic area-compression idea.

2. **Yong Su — WebGPU Water (`jeantimex/webgpu-water`)**
   - Notice: `Copyright (c) 2026 Su`
   - License: MIT License
   - Role: Audited as a reference implementation (commit `59d680ce4d39d62758fb10820dc754adedf622c9`). Its code is not vendored or executed as a dependency.

## Explicitly Excluded Assets (Do Not Copy or Use)

The following files from `jeantimex/webgpu-water/public/` are **explicitly excluded** from this repository, tests, and any commercial renders or LoRA training datasets due to unverified or missing commercial provenance:

- `public/tiles.jpg` — Third-party Flickr texture (`zooboing/3682834083`); license not covered by MIT and not independently verified for commercial/LoRA use.
- `public/xpos.jpg`, `public/xneg.jpg`, `public/ypos.jpg`, `public/yneg.jpg`, `public/zpos.jpg`, `public/zneg.jpg` — Zero provenance or license listed anywhere in the upstream repository (`yneg.jpg` is a byte-for-byte duplicate of `ypos.jpg`).

Use only procedurally generated textures or cleared CC0 assets (e.g., Poly Haven CC0 HDRIs and surface textures) and record every external asset in the project license ledger.
