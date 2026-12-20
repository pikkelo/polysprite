# Third-party notices

Polysprite's source code and documentation use the [MIT License](LICENSE).

## Bundled software and assets

- [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), modified by Polysprite. Copyright (c) 2023 leejet. MIT. [Dependency notices](LICENSES/stable-diffusion-cpp-notices.md)
- [Desktop component notices](LICENSES/desktop-component-notices.md) cover the other native libraries, desktop runtimes, and fonts.
- Swatches come from the [Lospec Palette List](https://lospec.com/palette-list). [Individual palette sources](LICENSES/palette-sources.md)

## Hunyuan3D

Polysprite contributors provide Polysprite and modified Tencent's background remover for the Rust port. Tencent is not affiliated with, associated with, sponsoring, or endorsing Polysprite or its features.

The port, Hunyuan3D-2mini Turbo and Hunyuan3D-2 Paint use the [Tencent-Hunyuan3D-2.0-Community-License.txt](LICENSES/Tencent-Hunyuan3D-2.0-Community-License.txt). Sections 5(a) and 5(b) require compliance with applicable law and the Acceptable Use Policy in Exhibit A. They restrict using the works or their outputs to improve models other than Hunyuan3D 2.0 or its derivatives. [Upstream notices](LICENSES/hunyuan3d/NOTICE)

> Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0 Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of “Tencent Hunyuan” are owned by Tencent or its affiliate.

The [third-party model card](https://huggingface.co/pikkelo/polysprite-third-party-models) identifies `hy3d_shape/dinov2_giant_1022_q8_0.gguf` as the Hunyuan3D-2mini Turbo image conditioner. Meta's DINOv2 Giant uses [Apache-2.0](LICENSES/Apache-2.0.txt) alongside the Tencent licence above.

Polysprite fine-tuned TAESD (MIT) on Hunyuan3D-2 Paint latents for [`hy3d_paint/preview_tae.safetensors`](https://huggingface.co/pikkelo/polysprite-models). The Tencent licence and Acceptable Use Policy apply when used with Paint weights. [Component credits](LICENSES/desktop-component-notices.md)

## Anima

CircleStone Labs LLC licenses Anima and its derivatives directly to recipients for non-commercial, non-production use. Section 2(e) permits commercial use of generated images subject to the licence. [CircleStone licence](LICENSES/CircleStone-Labs-Non-Commercial-License-v1.2.md)

Polysprite contributors modified Anima for the alpha, pixel-art, Game CG, front T-pose and MV-Paint adapters and LoRAs. The CircleStone notice also applies to [ElectronGirl's reference adapter](https://huggingface.co/ElectronGirl/anima-ref-adapter), [SnapRef v3](https://huggingface.co/0ppxnhximxr/snapref-v3) and [TaihoC's VACE depth weights](https://huggingface.co/TaihoC/Anima-ControlNet-VACE-Depth). Polysprite's native VACE code uses MIT. [Reference adapter, SnapRef and VACE weights licence](LICENSES/anima-vace-depth/LICENSE.md)

The [Polysprite model card](https://huggingface.co/pikkelo/polysprite-models) lists three Anima decoders in `anima/vae/` under the CircleStone Labs Non-Commercial License v1.2 and NVIDIA Open Model License. `pixel_alpha_tae.safetensors` decodes pixel-art cutouts, `pixel_tae.safetensors` decodes pixel art and live previews, and `alpha_tae.safetensors` decodes transparency.

> The CircleStone Model is licensed by CircleStone Labs LLC under the CircleStone Non-Commercial License. Copyright CircleStone Labs LLC.
> IN NO EVENT SHALL CIRCLESTONE LABS LLC BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH USE OF THIS MODEL.

Polysprite distributes quantized versions of Anima Turbo and VACE Depth. Anima derives from NVIDIA Cosmos-Predict2-2B-Text2Image. [NVIDIA Open Model License](LICENSES/NVIDIA-Open-Model-License.txt) and [attribution notice](LICENSES/anima/NOTICE)

> Licensed by NVIDIA Corporation under the NVIDIA Open Model License

> Built on NVIDIA Cosmos

## Other model weights

- [Qwen3 0.6B Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) and [Qwen-Image VAE](https://huggingface.co/Qwen/Qwen-Image), copyright 2024 Alibaba Cloud. [Apache-2.0](LICENSES/Apache-2.0.txt).
- [SkinTokens](https://huggingface.co/VAST-AI/SkinTokens) by VAST and its [LocalAI GGUF conversion](https://huggingface.co/LocalAI-io/SkinTokens-GGUF). [MIT](LICENSES/skintokens/LICENSE).
