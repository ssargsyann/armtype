# ArmType third-party notices

## Armenian spelling in the web editor

- **UniParser Eastern Armenian, MIT.** ArmType uses the published preprocessed Eastern Armenian National Corpus (EANC) word frequencies and analyzed word forms from the [pinned UniParser snapshot](https://github.com/timarkh/uniparser-grammar-eastern-armenian/tree/01acfa70478b838a802beb8b7fd0944a453fc5c1/wordlists). ArmType builds a case-folded, single-edit search index from those files. [Eastern Armenian National Corpus publication](https://aclanthology.org/2022.digitam-1.5/). The source corpus and its underlying texts retain their own terms.
- **SymSpellPy 6.10.2, MIT.** Python port by mmb L, based on Wolf Garbe's SymSpell. The notices for this and the pinned UniParser snapshot are reproduced below.
- **Earlier spelling experiments.** [martakert/hyspell](https://github.com/martakert/hyspell/blob/552ec8ea46af3113b39bf4f7191e64f6675c7863/LICENSE) (CC0-1.0) was used by the previous editor. [HySpell 3.0.1](https://github.com/hyspell/HySpell_3.0.1/blob/e70dae35c1c926305fde7bf073cb235f8bac16a6/LICENSE.md) (MIT, Haro Mherian / hyspell.com) was evaluated separately.

## Models

- **Text conversion.** [Google ByT5-small](https://huggingface.co/google/byt5-small), [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0). ArmType fine-tuned the original model into its own 800k-Contrast checkpoint. For a future distribution of derived weights, retain the upstream license and applicable notices, identify the ArmType modifications, and review the training data terms below.
- **Default dictation backend.** [NVIDIA Armenian FastConformer](https://huggingface.co/nvidia/stt_hy_fastconformer_hybrid_large_pc), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). ArmType uses [Vana Labs' INT8 ONNX export](https://huggingface.co/Vana-Labs/stt-fastconformer-armenian) (same license, with NVIDIA credited for the original model and Vana Labs for the format conversion and quantization). ArmType formats the recognized text in the editor.
- **Optional Faster-Whisper backend.** [OpenAI Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) and [deepdml's CTranslate2 conversion](https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2) declare MIT. The model conversion is credited separately from the inference libraries.

## Runtime and developer dependencies

| Component | Upstream license |
| --- | --- |
| [FastAPI](https://github.com/fastapi/fastapi/blob/master/LICENSE) | MIT |
| [Modal Python SDK](https://github.com/modal-labs/modal-client/blob/main/LICENSE) | Apache-2.0. The hosted Modal service has its own terms. |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | BSD-style, with additional bundled notices in the distribution |
| [Transformers](https://github.com/huggingface/transformers/blob/main/LICENSE), [SentencePiece](https://github.com/google/sentencepiece/blob/master/LICENSE) | Apache-2.0 |
| [JiWER](https://github.com/jitsi/jiwer/blob/master/LICENSE) | Apache-2.0 |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper/blob/master/LICENSE), [CTranslate2](https://github.com/OpenNMT/CTranslate2/blob/master/LICENSE), [onnx-asr](https://github.com/istupakov/onnx-asr/blob/main/LICENSE), [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) | MIT |
| [PyAV](https://github.com/PyAV-Org/PyAV/blob/main/LICENSE.txt) | BSD-3-Clause. Packaged FFmpeg libraries have separate notices. |

Python wheels and OS packages retain their packaged notices. A separately distributed container or dependency bundle should retain the notices for its exact dependency versions and bundled native libraries. This is a list of the main ArmType components, not a full container bill of materials.

## Training data

- [Yerevan City Magazine / OpenSLR 153](https://openslr.org/153/), Qaghaki Amsagir LLC, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). ArmType extracted and normalized text and generated parallel transliteration examples. A redistribution of the adapted corpus must preserve attribution, the license, and the changes notice.
- [Armenian Wikipedia / Wikimedia dumps](https://dumps.wikimedia.org/hywiki/) and [Wikimedia Terms of Use](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use). ArmType retains the source snapshot and provenance. Preserve per-page credit or source links, changes, and applicable CC BY-SA or GFDL terms if redistributing extracts. Use the terms applicable to the actual snapshot and page.
- [Tatoeba via OPUS](https://opus.nlpl.eu/datasets/Tatoeba), [CC BY 2.0 France](https://creativecommons.org/licenses/by/2.0/fr/). Keep sentence-level attribution and provenance for any exported extracts, and follow the specific source terms.
- [Google FLEURS](https://huggingface.co/datasets/google/fleurs), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Armenian evaluation audio comes from the `hy_am` test split.
- Private examples remain in the authorized workspace. ArmType's MIT license applies to its own source code.

## Full notices included with the spelling index

### UniParser Eastern Armenian

Copyright (c) 2006-2021 Timofey Arkhangelskiy <timarkh@gmail.com>, Alexei Fedorenko, Victoria Khurshudyan, Alexey Polyakov and other contributors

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

### SymSpellPy 6.10.2

MIT License

Copyright (c) 2025 mmb L (Python port https://github.com/mammothb/symspellpy)
Copyright (c) 2021 Wolf Garbe (Original C# implementation https://github.com/wolfgarbe/SymSpell)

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
