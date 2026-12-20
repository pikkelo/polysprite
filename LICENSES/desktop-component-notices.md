# Desktop component notices

## Model components

| Component | Credit and licence |
|---|---|
| [DINOv2 Giant](https://github.com/facebookresearch/dinov2) | Copyright (c) Meta Platforms, Inc. and affiliates. [Apache-2.0](Apache-2.0.txt). Polysprite converted the [Hunyuan3D-2mini Turbo ONNX export](https://huggingface.co/creador/hunyuan3d-2mini-turbo-onnx) to Q8_0 GGUF. [Tencent licence](Tencent-Hunyuan3D-2.0-Community-License.txt). |
| [TAESD](https://github.com/madebyollin/taesd) | Copyright (c) 2023 Ollin Boer Bohan. [MIT](../LICENSE). Fine-tuned by Polysprite for [Hunyuan3D-2 Paint previews](../THIRD_PARTY_NOTICES.md#hunyuan3d). |
| [Anima decoders](https://huggingface.co/pikkelo/polysprite-models) | Polysprite contributors. [CircleStone Labs Non-Commercial License v1.2](CircleStone-Labs-Non-Commercial-License-v1.2.md) and [NVIDIA Open Model License](NVIDIA-Open-Model-License.txt). [Files and attribution](../THIRD_PARTY_NOTICES.md#anima). |

## Native libraries

| Component | Credit and licence |
|---|---|
| [ggml](https://github.com/ggml-org/ggml) and [llama.cpp](https://github.com/ggml-org/llama.cpp) | Copyright (c) 2023-2026 The ggml authors. The adapted JSON grammar converter carries the 2023-2024 notice. MIT. |
| [Anima Reference Adapter](https://github.com/ArcAnima/ComfyUI-Anima-Ref-Adapter) | ElectronGirl. Ported by Polysprite contributors. [Apache-2.0](Apache-2.0.txt). |
| [SkinTokens rigging runtime](https://github.com/localai-org/skin-tokens.cpp) | Modified by Polysprite contributors. [Apache-2.0](Apache-2.0.txt) and [upstream notices](skintokens/NOTICE). |
| [Pixel detector](https://github.com/Astropulse/pixeldetector) | Copyright (c) 2023 Astropulse. Ported by Polysprite contributors. MIT. |
| [three.js](https://github.com/mrdoob/three.js), GLTFLoader and OrbitControls | Copyright 2010-2021 Three.js Authors. MIT. |
| [QuickJS-NG](https://github.com/quickjs-ng/quickjs) | [MIT licence and copyright notices](quickjs-ng/LICENSE). |

The [MIT permission and warranty terms](../LICENSE) apply to the MIT entries above.

## Desktop runtimes

- The Windows package includes the Microsoft Visual C++ runtime (`vcruntime140.dll`, `vcruntime140_1.dll`, `msvcp140.dll`, `msvcp140_1.dll`, `msvcp140_atomic_wait.dll`, `msvcp140_codecvt_ids.dll`) and the OpenMP runtime (`vcomp140.dll`) in `runtime/`, copyright Microsoft Corporation. They are redistributed under Microsoft's Visual Studio redistributable terms ([Distributable Code for Microsoft Visual Studio 2022](https://aka.ms/vs/17/redist.txt)).
- ONNX Runtime and its WebGPU provider are copyright Microsoft Corporation, MIT. The Windows provider includes DirectX Shader Compiler and DirectX 12 Agility SDK binaries under Microsoft's redistribution terms. [Microsoft licence](onnxruntime/LICENSE) and [third-party notices](onnxruntime/ThirdPartyNotices.txt).
- Windows uses the system's Microsoft Edge WebView2 runtime. The SteamOS shell bundles Chromium Embedded Framework. [CEF and Chromium licences](cef-chromium.txt). Chromium includes FFmpeg under terms that include [LGPL-2.1](LGPL-2.1.txt).
- Tauri is available under MIT or [Apache-2.0](Apache-2.0.txt). Its dependency trees include unmodified [MPL-2.0](MPL-2.0.txt) crates. Source for the locked versions is available below.

Windows locked sources: [cssparser 0.37.0](https://static.crates.io/crates/cssparser/cssparser-0.37.0.crate), [cssparser 0.38.0](https://static.crates.io/crates/cssparser/cssparser-0.38.0.crate), [cssparser-macros 0.7.1](https://static.crates.io/crates/cssparser-macros/cssparser-macros-0.7.1.crate), [dtoa-short 0.3.5](https://static.crates.io/crates/dtoa-short/dtoa-short-0.3.5.crate), [option-ext 0.2.0](https://static.crates.io/crates/option-ext/option-ext-0.2.0.crate), [selectors 0.38.0](https://static.crates.io/crates/selectors/selectors-0.38.0.crate), [selectors 0.41.0](https://static.crates.io/crates/selectors/selectors-0.41.0.crate).

SteamOS locked sources: [cssparser 0.29.6](https://static.crates.io/crates/cssparser/cssparser-0.29.6.crate), [cssparser 0.37.0](https://static.crates.io/crates/cssparser/cssparser-0.37.0.crate), [cssparser-macros 0.6.1](https://static.crates.io/crates/cssparser-macros/cssparser-macros-0.6.1.crate), [cssparser-macros 0.7.1](https://static.crates.io/crates/cssparser-macros/cssparser-macros-0.7.1.crate), [dtoa-short 0.3.5](https://static.crates.io/crates/dtoa-short/dtoa-short-0.3.5.crate), [option-ext 0.2.0](https://static.crates.io/crates/option-ext/option-ext-0.2.0.crate), [selectors 0.24.0](https://static.crates.io/crates/selectors/selectors-0.24.0.crate), [selectors 0.38.0](https://static.crates.io/crates/selectors/selectors-0.38.0.crate).

The licence texts of the other Rust crates compiled into the app are in [rust-crates.txt](rust-crates.txt), generated when the package is built.

## Fonts

All five bundled fonts use the SIL Open Font License 1.1.

| Font | Copyright and licence |
|---|---|
| DM Mono | [Copyright 2020 The DM Mono Project Authors](../app/ui/vendor/fonts/licenses/dmmono-OFL.txt) |
| Nunito | [Copyright 2014 The Nunito Project Authors](../app/ui/vendor/fonts/licenses/nunito-OFL.txt) |
| Pixelify Sans | [Copyright 2021 The Pixelify Sans Project Authors](../app/ui/vendor/fonts/licenses/pixelifysans-OFL.txt) |
| Silkscreen | [Copyright 2001 The Silkscreen Project Authors](../app/ui/vendor/fonts/licenses/silkscreen-OFL.txt) |
| VT323 | [Copyright 2011 The VT323 Project Authors](../app/ui/vendor/fonts/licenses/vt323-OFL.txt) |

## xatlas

[xatlas-rs-v2](https://crates.io/crates/xatlas-rs-v2/0.1.4) includes xatlas and the following upstream notices.

MIT License

Copyright (c) 2018-2020 Jonathan Young

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

thekla_atlas
https://github.com/Thekla/thekla_atlas
MIT License
Copyright (c) 2013 Thekla, Inc
Copyright NVIDIA Corporation 2006 -- Ignacio Castano <icastano@nvidia.com>

Fast-BVH
https://github.com/brandonpelfrey/Fast-BVH
MIT License
Copyright (c) 2012 Brandon Pelfrey

 Copyright (c) 2004-2010, Bruno Levy
 All rights reserved.

 Redistribution and use in source and binary forms, with or without
 modification, are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice,
 this list of conditions and the following disclaimer.
 * Redistributions in binary form must reproduce the above copyright notice,
 this list of conditions and the following disclaimer in the documentation
 and/or other materials provided with the distribution.
 * Neither the name of the ALICE Project-Team nor the names of its
 contributors may be used to endorse or promote products derived from this
 software without specific prior written permission.

 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 POSSIBILITY OF SUCH DAMAGE.

 If you modify this software, you should include a notice giving the
 name of the person performing the modification, the date of modification,
 and the reason for such modification.

 Contact: Bruno Levy

    levy@loria.fr

    ALICE Project
    LORIA, INRIA Lorraine,
    Campus Scientifique, BP 239
    54506 VANDOEUVRE LES NANCY CEDEX
    FRANCE
