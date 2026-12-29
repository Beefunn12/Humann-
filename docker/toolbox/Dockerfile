# humann-toolbox: everything a medvid render machine needs, pinned. Built by .github/workflows/toolbox.yml.
# No Blender, no Hugging Face: every binary/model comes from PyPI, Debian or a GitHub release (sha256-checked).
FROM python:3.11-slim-trixie
LABEL org.opencontainers.image.source="https://github.com/Beefunn12/Humann-" \
      org.opencontainers.image.description="medvid render toolbox v2: ffmpeg, Mitsuba 3 + OIDN, depth/matte/inpaint ONNX, Kokoro TTS (timed), audio, QC" \
      org.opencontainers.image.licenses="MIT"
ARG FFMPEG_URL=https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-12-28-13-27/ffmpeg-n8.1.4-54-gc9f829d653-linux64-gpl-8.1.tar.xz
ARG FFMPEG_SHA=36c52e9476011fc7488035ac39f7586d8214e2a33df3d25737075cad9927f339
ARG OIDN_URL=https://github.com/RenderKit/oidn/releases/download/v2.5.1/oidn-2.5.1.x86_64.linux.tar.gz
ARG OIDN_SHA=743c3e2aff8c220d5d70fe6cb970fb3d36f2702d2693c61d1d148e404cf37cd6
ARG GH_URL=https://github.com/cli/cli/releases/download/v2.108.0/gh_2.108.0_linux_amd64.tar.gz
ARG GH_SHA=09e70fd99387e52be0194131aafbac111d3404970ccc0a936f77654bba5f691e
ARG KOKORO_REL=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1
ARG KOKORO_SHA=beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a
ARG VOICES_SHA=bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d
# v2: layered-plate models, all GitHub-hosted (no Hugging Face), sha256-pinned
ARG DEPTH_URL=https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits.onnx
ARG DEPTH_SHA=d2b11a11c1d4a12b47608fa65a17ee9a4c605b55ee1730c8e3b526304f2562be
ARG ISNET_URL=https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx
ARG ISNET_SHA=60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a
ARG U2NETP_URL=https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx
ARG U2NETP_SHA=309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8
ARG LAMA_URL=https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/inpainting_lama/inpainting_lama_2025jan.onnx
ARG LAMA_SHA=7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    DRJIT_LIBLLVM_PATH=/usr/lib/libLLVM.so \
    MEDVID_KOKORO_DIR=/opt/models/kokoro MEDVID_MODELS=/opt/models OIDN_DENOISE=/opt/oidn/bin/oidnDenoise \
    PATH=/opt/ffmpeg/bin:/opt/oidn/bin:/opt/gh/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl ca-certificates xz-utils jq zstd zip unzip libllvm19 libatomic1 libgl1 libegl1 libgomp1 \
      libfontconfig1 libxrender1 libsndfile1 espeak-ng fonts-dejavu-core libglib2.0-0t64 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf "$(ls /usr/lib/x86_64-linux-gnu/libLLVM*.so* | head -1)" /usr/lib/libLLVM.so && ls -l /usr/lib/libLLVM.so
RUN set -eu; cd /tmp \
 && curl -fsSL -o ff.tar.xz "$FFMPEG_URL" && echo "$FFMPEG_SHA  ff.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/ffmpeg && tar -xf ff.tar.xz -C /opt/ffmpeg --strip-components=1 && rm ff.tar.xz \
 && curl -fsSL -o oidn.tgz "$OIDN_URL" && echo "$OIDN_SHA  oidn.tgz" | sha256sum -c - \
 && mkdir -p /opt/oidn && tar -xzf oidn.tgz -C /opt/oidn --strip-components=1 && rm oidn.tgz \
 && curl -fsSL -o gh.tgz "$GH_URL" && echo "$GH_SHA  gh.tgz" | sha256sum -c - \
 && mkdir -p /opt/gh && tar -xzf gh.tgz -C /opt/gh --strip-components=1 && rm gh.tgz \
 && mkdir -p /opt/models/kokoro && cd /opt/models/kokoro \
 && curl -fsSL -o kokoro-v1.0.onnx "$KOKORO_REL/kokoro-v1.0.onnx" && echo "$KOKORO_SHA  kokoro-v1.0.onnx" | sha256sum -c - \
 && curl -fsSL -o voices-v1.0.bin "$KOKORO_REL/voices-v1.0.bin" && echo "$VOICES_SHA  voices-v1.0.bin" | sha256sum -c -
RUN set -eu; mkdir -p /opt/models/depth /opt/models/matte /opt/models/inpaint \
 && curl -fsSL -o /opt/models/depth/depth_anything_v2_vits.onnx "$DEPTH_URL" && echo "$DEPTH_SHA  /opt/models/depth/depth_anything_v2_vits.onnx" | sha256sum -c - \
 && curl -fsSL -o /opt/models/matte/isnet-general-use.onnx "$ISNET_URL" && echo "$ISNET_SHA  /opt/models/matte/isnet-general-use.onnx" | sha256sum -c - \
 && curl -fsSL -o /opt/models/matte/u2netp.onnx "$U2NETP_URL" && echo "$U2NETP_SHA  /opt/models/matte/u2netp.onnx" | sha256sum -c - \
 && curl -fsSL -o /opt/models/inpaint/inpainting_lama_2025jan.onnx "$LAMA_URL" && echo "$LAMA_SHA  /opt/models/inpaint/inpainting_lama_2025jan.onnx" | sha256sum -c - \
 && printf 'depth: Depth Anything V2 Small (Apache-2.0) fabio-sim/Depth-Anything-ONNX v2.0.0\nmatte: ISNet general-use, u2netp (Apache-2.0) via danielgatis/rembg v0.0.0\ninpaint: LaMa (Apache-2.0) via opencv/opencv_zoo inpainting_lama\nkokoro: kokoro-onnx model-files-v1.1 (Apache-2.0 weights)\n' > /opt/models/ATTRIBUTION.txt
COPY docker/toolbox/requirements.txt /opt/toolbox/requirements.txt
RUN pip install --upgrade pip && pip install -r /opt/toolbox/requirements.txt \
 && pip uninstall -y opencv-python opencv-contrib-python 2>/dev/null; \
    pip install --force-reinstall --no-deps "$(grep opencv-python-headless /opt/toolbox/requirements.txt)"
COPY engine /opt/medvid-src/engine
RUN pip install "/opt/medvid-src/engine[otio,tts,render3d]" && pip freeze > /opt/toolbox/freeze.txt
COPY docker/toolbox/selftest.py /opt/toolbox/selftest.py
RUN python /opt/toolbox/selftest.py --quick && touch /opt/toolbox/READY
WORKDIR /work
