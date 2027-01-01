# Voice-cloning engines

Higgs Audio V3 and Drama 3 read the book using your own reference recordings. Both run as a local server. For the basic setup, see the [README](../README.md).

## Local Higgs Audio V3

For Higgs, use Python and FFmpeg, plus [Ollama](usage.md#convert-an-epub) if you want character voices. You can skip the Qwen3-TTS installation. In a separate environment, follow the [SGLang-Omni Higgs cookbook](https://sgl-project.github.io/sglang-omni/cookbook/higgs_tts.html) for your hardware and obtain access to the [V3 weights](https://huggingface.co/bosonai/higgs-audio-v3-tts-4b).

Prepare a local `voices` directory. For each cast name you plan to approve, put a reference recording you have permission to use and its exact UTF-8 transcript there, for example `ryan.wav` and `ryan.txt` for the narrator and `vivian.wav` and `vivian.txt` for Alice. Use lowercase names from the cast prompt. The names are labels for your own recordings. Choose distinct clips and override proposals for which you have no clip. You can also add clips under your own lowercase names, such as `narrator.wav` and `narrator.txt`, and pick them as the narrator or for any character. A clip named `narrator` is the start menu's default.

Start the server from the project directory with access to just the reference directory.

```sh
hf download bosonai/higgs-audio-v3-tts-4b
sgl-omni serve --model-path bosonai/higgs-audio-v3-tts-4b \
  --allowed-local-media-path "$PWD/voices" --host 127.0.0.1 --port 8000
```

In another terminal run the conversion from the same directory.

```sh
python3 -m audiobook_ai convert example_data/alice-in-wonderland-chapter-1.epub alice-higgs.mp3 \
  --chapters 1 --backend higgs --voices voices --skip-transcript-check
ffmpeg -v error -xerror -i alice-higgs.mp3 -f null -
```

The first time a voice is used, the CLI saves a voice profile next to its clip, such as `voices/ryan.json`. It records the reference clip's SHA-256 digest, its transcript, a fixed seed and the sampling settings: temperature 0.6, top-p 0.8 and top-k 30. Every passage and every later run sends the same profile, so a character keeps one sound throughout the book. The exception is a Take that is rejected: recording it again with the same seed could repeat the same mistake, so each further attempt at that passage adds one to the profile's seed. The workspace remembers the attempt, so this also holds after a restart, and the profile itself does not change. If you remove the seed from a profile, the first attempt is sent without one and further attempts use 1, 2 and so on. If `ryan.wav` or `ryan.txt` changes afterward, conversion stops instead of mixing two versions of the voice. Delete `ryan.json` to keep the new clip. You can edit the seed or sampling values in the profile. Lower temperatures vary less but are more likely to skip or repeat words, which Transcript Checks catch. Recordings made before a profile changed keep their old sound, so use a fresh workspace to hear the change throughout.

With `--voice ryan`, one narrator reads the whole book and Ollama is not needed. Without `--voice`, or with `--voice-cast`, Higgs and Drama 3 analyze the chapters and ask you to approve a voice per character. Each passage goes to the local server with one reference clip, its transcript and any delivery token. Use `--whisper-model models/ggml-base.en.bin` in place of `--skip-transcript-check` for the same checks as Qwen3-TTS.

## Fish Audio Drama 3

[Drama 3](https://huggingface.co/fishaudio/drama-3) is a 35B-parameter model that uses the same `voices` directory and cast approval as Higgs. It runs through [audio.cpp](https://github.com/0xShug0/audio.cpp/blob/main/docs/models/fish_drama3.md), which can read the model's experts from disk as needed, so the whole model does not have to fit in GPU memory. Check the model's license before using the recordings commercially.

Install an audio.cpp CUDA build and a Drama 3 GGUF. [Jmica/Drama-3-GGUF](https://huggingface.co/Jmica/Drama-3-GGUF) has ready-made 2-bit to 4-bit packages. For higher quality, convert the official weights with audio.cpp's `tools/gguf/fish_drama3_convert.py` and `--expert-type q8_0`. That needs about 42 GB for the download, 73 GB for an intermediate file and 40 GB for the result.

Save a server config such as `drama3-server.json`. The model `id` must be `drama-3` and the port must be 8001.

```json
{
  "host": "127.0.0.1", "port": 8001, "backend": "cuda", "threads": 8, "lazy_load": true,
  "models": [{
    "id": "drama-3", "family": "fish_drama3", "task": "tts", "mode": "offline",
    "path": "/absolute/path/to/drama-3.gguf",
    "session_options": {
      "moe_disk_experts": true, "moe_expert_cache_size": 8, "moe_cpu_expert_layers": 0,
      "moe_disk_expert_read_threads": 8,
      "fish_drama3.context_length": 4096, "fish_drama3.codec_window_frames": 32
    },
    "default_request_options": {"max_tokens": 1024, "text_chunk_size": 300}
  }]
}
```

These settings peak at about 10 GB of GPU memory with 8-bit weights. Raise `moe_expert_cache_size` on a larger GPU. Start the server, then run the conversion in another terminal.

```sh
audiocpp_server --config drama3-server.json --no-ui
python3 -m audiobook_ai convert example_data/alice-in-wonderland-chapter-1.epub alice-drama3.mp3 \
  --chapters 1 --backend drama3 --voices voices --skip-transcript-check
```

Delivery cues become bracketed directions such as `[whispering]`. Voice profiles are saved separately from the Higgs ones, such as `voices/ryan.drama3.json`, with a fixed seed, temperature 1.0 and top-p 0.9. Further attempts at a rejected Take change the seed as they do for Higgs. Drama 3 occasionally repeats words or adds long reactions, so prefer `--whisper-model` over `--skip-transcript-check` for a whole book.
