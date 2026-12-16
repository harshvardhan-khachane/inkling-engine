# inkling-engine

Run Inkling-2-Mini, a 26B mixture-of-experts model, on a laptop with a 4 GB GPU. It's fast enough to leave running while you code.

I wanted a local model I could keep next to my editor. My laptop is a ROG Zephyrus G14: GTX 1650 with 4 GB, Ryzen 7 5800HS, 24 GB of RAM. Inkling is 8.5 GB even at 2-bit, so it doesn't fit on the card, and my first stock llama.cpp run did 1.4 tokens a second.

It now does **13.7 tok/s** in the background and **15.2 tok/s** when I'm only chatting, and my editor and builds still win when they need the CPU.

Under the hood it's a PowerShell script around the official llama.cpp build. The interesting part is *where* it puts the model's experts.

## The trick: looped layers go on the GPU first

Inkling is a looped transformer. Layers 6 to 17 run three times for every token. So putting one of those expert layers on the GPU saves three times as much CPU work as any other layer.

llama.cpp's `--n-cpu-moe` fills the GPU from the *last* layers, and those only run once. inkling-engine reads the GGUF tensor table itself, works out how much VRAM you really have, and fills it with looped layers first. Same 5 layers on the GPU: **14.7 tok/s vs 13.0** with the default order (+13%), and 324 MiB less VRAM.

It pays twice. Every expert layer that runs on the CPU costs a GPU → CPU → GPU handoff, and on Windows each one waits on the display driver. A looped layer on the GPU removes 6 handoffs per token. A normal layer removes 2.

## Numbers

All measured on my G14 on 2026-12-09.

| Setup | Generation | Prompt |
|---|---|---|
| conda-forge llama.cpp (no AVX2), q3 | 1.4 tok/s | 2 tok/s |
| Official build (AVX2), q3, 2 GPU expert layers | ~9 tok/s | ~25 tok/s |
| q2, background mode (6 threads, low priority, 5 GPU layers) | 13.7 tok/s | 42 tok/s |
| q2, max mode (8 threads, weights in RAM) | 15.2 tok/s | 43 tok/s |

When nobody's using it, the server unloads the model and sits at 0.6 GB of RAM and 75 MB of VRAM. The first request after that takes about 18 seconds.

## What didn't work

I tried all of these and measured them. They were slower on this machine, so they're off.

- **Speculative decoding.** n-gram drafting got 13.6 tok/s vs 14.1 plain. Inkling's own DSpark drafter got 11.2. Checking a batch of draft tokens means reading every expert any of them picked, from RAM, and that costs more than it saves.
- **Experts on the integrated Radeon GPU** through Vulkan: 3.1 tok/s.
- **llama.cpp's op offload** for prompts. On this looped graph it wants a 5.6 GB buffer.
- **Thread pinning.**
- **A 6th GPU layer.** It measured 15.5 tok/s, but spilled into shared memory in 2 runs out of 9, and then prompts crawled at 7 tok/s. Windows doesn't throw an error when VRAM spills, it just gets slow. So the tuner leaves headroom now.

The biggest win was the boring one. The conda-forge Windows build of llama.cpp is compiled without AVX2. Same model, same placement: 1.4 tok/s with that build, about 10 with the official one.

## Try it

You need Windows 10 or 11 and an NVIDIA GPU. I've only tested my own laptop. The tuner measures your machine instead of assuming mine, so other cards should work, but please open an issue if yours doesn't.

```
git clone https://github.com/harshvardhan-khachane/inkling-engine
cd inkling-engine
.\inkling setup     # downloads llama.cpp and the 8.5 GB model, checks the hashes
.\inkling tune      # about 15 minutes: finds the best layout for your machine
.\inkling start     # starts the server in the background
```

Open http://127.0.0.1:8080 for a chat UI, or point anything that speaks the OpenAI API at it:

```
base_url = http://127.0.0.1:8080/v1    api_key = anything    model = inkling-2-mini
```

`inkling stop` stops it, `inkling chat` chats in the terminal, and `inkling test` asks three questions and prints the speed. Add the folder to your PATH if typing `.\` gets old.

A few flags worth knowing:

- `-Mode max` when you're only chatting. `background` is the default.
- `-Quant q3` for better answers if you can spare 4 GB more RAM. Run `setup` and `tune` with it first.
- `-Effort` goes from `none` to `max` (default `low`), and `-Budget 4096` caps the thinking tokens per reply.
- `-Ctx 16384` sets the context length, and `-IdleUnload 600` the seconds before it unloads.

## With coding agents

I gave Pi, opencode and Hermes Agent the same small task ("create hello.js and run it with node"), and all three passed. I'd use Pi. Its system prompt is 1.7K tokens, so the first reply comes in about 45 seconds. opencode and Hermes send 12-13K tokens up front, and reading that at ~40 tok/s takes 5 to 6 minutes. After the first turn they're all fine, because only the new bits get processed.

Start the server with `-Ctx 32768` for Pi and opencode, and `-Ctx 65536` for Hermes.

## What's in here

```
inkling.cmd            entry point
engine/inkling.ps1     planner, tuner, launcher, downloader
engine/GgufReader.cs   reads GGUF metadata and the tensor table
engine/pdl.sh          the same parallel downloader, for Git Bash
docs/blog.html         the story in plain words, with drawings
docs/book.html         the full engineering write-up
```

`setup` creates `runtime/` and `models/`, and `tune` writes `tuned-q2.json`. None of those are in the repo.

Why a custom downloader? GitHub throttled each connection to about 20 KB/s on my network, so it fetches files over 32 parallel ranges.

## Notes

- Sampling follows the model card: temperature 1.0, top-p 1.0, no top-k, min-p 0.
- The model can get stuck reasoning in circles on debugging tasks. That's why there's a default thinking budget.
- q2 is Unsloth's UD-Q2_K_XL and picks the same top token as the 8-bit reference 91.6% of the time. q3 (UD-Q3_K_XL) gets 96.3%.
- I'm not affiliated with Thinking Machines. I just like the model.

## License

MIT
