#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_dir"
whisper_ref="b4938"
whisper_dir="$project_dir/.runtime/whisper.cpp"
model_name="${1:-base}"

case "$model_name" in
  tiny|tiny.en|base|base.en|small|small.en|medium|medium.en|large-v3|large-v3-turbo) ;;
  *) echo "Unsupported model: $model_name" >&2; exit 1 ;;
esac

command -v ffmpeg >/dev/null || { echo "Install ffmpeg first (macOS: brew install ffmpeg)." >&2; exit 1; }
if command -v cmake >/dev/null; then
  cmake_cmd=(cmake)
elif command -v uv >/dev/null; then
  cmake_cmd=(uv tool run --from cmake cmake)
else
  echo "Install CMake or uv first." >&2
  exit 1
fi

mkdir -p .runtime models
if [ ! -d "$whisper_dir" ]; then
  git clone --depth 1 --branch "$whisper_ref" https://github.com/ggml-org/whisper.cpp.git "$whisper_dir"
fi
if [ "$(git -C "$whisper_dir" rev-parse HEAD)" != "$(git -C "$whisper_dir" rev-parse "$whisper_ref^{commit}")" ]; then
  echo "Expected whisper.cpp $whisper_ref in $whisper_dir; existing checkout was left untouched." >&2
  exit 1
fi
"${cmake_cmd[@]}" -S "$whisper_dir" -B "$whisper_dir/build" -DCMAKE_BUILD_TYPE=Release -DWHISPER_BUILD_TESTS=OFF
"${cmake_cmd[@]}" --build "$whisper_dir/build" --config Release --target whisper-cli --parallel 4

model_path="$project_dir/models/ggml-$model_name.bin"
if [ ! -s "$model_path" ]; then
  curl --fail --location --retry 3 \
    "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-$model_name.bin" \
    --output "$model_path.download"
  mv "$model_path.download" "$model_path"
fi
printf '\nReady. WHISPER_MODEL=%s\n' "$model_path"
