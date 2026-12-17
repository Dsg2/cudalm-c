# cudalm

A single-file CUDA trainer and inference engine for small Mixture-of-Experts language models. It also includes its
own data toolchain (BPE tokenizer training, corpus encoding and mixing, Hugging Face downloads), a console menu, a
chat benchmark, and GGUF export.

- Models are MoE transformers with top-k routing. An optional hashed n-gram "engram" memory is attached to chosen layers.
- QLM mode: 4-bit weights with an integer AdamW optimizer, so a ~100M-parameter model trains in a few GB of VRAM.
- The schedule is WSD/cosine, checkpoints can be resumed, and chat SFT works with an assistant-only loss mask (ChatML).
- Everything except the optional helper tools is C/C++ in `cudalm.cu` plus a few headers. The only external library is cuBLAS.
- No NVIDIA GPU? `python build.py --cpu` builds the same program for the CPU (OpenMP + AVX2). See [CPU build](#cpu-build).

**Tested on:** Windows 11, an RTX 50-series GPU (sm_120), and CUDA 12.9. The RTX 20/30/40 builds are checked on that
card: each series' build runs there through its PTX, with exactly that series' code paths. They have not been run on real
RTX 20/30/40 hardware.

**Linux:** tested on Ubuntu 24.04 (WSL2, g++ 13) with the same GPU: `python3 build.py` (needs `build-essential`)
gives `./cudalm`; selftest, `lmeval` (identical scores to Windows), training, resume, `run` and `serve` all work, and training
is ~2% faster than on Windows (no WDDM watchdog syncs). The data toolchain (`cudalm data`) and the menu work too and
write byte-identical tokenizers, canon maps and corpora to the Windows build. Linux needs `python3` for NFKC in canon maps
and `curl` for the Hugging Face browser; the menu sends deleted folders to the Trash with `gio trash` and refuses to
delete without it.

**GPU support:** RTX 20, 30, 40 and 50. `build.py --arch` picks the series, and the source compiles only that series'
paths (`CUDALM_ARCH`; nothing is switched at run time):

| `--arch` | Series | Paths |
|---|---|---|
| `75` / `rtx20` | RTX 20 (Turing) | attention MMA as m16n8k8 pairs, synchronous tile loads, fp32 GEMMs |
| `86` / `rtx30` | RTX 30 (Ampere) | + m16n8k16 MMA, cp.async prefetch, bf16 GEMMs |
| `89` / `rtx40` | RTX 40 (Ada) | + FP8 GEMMs |
| `120` / `rtx50` | RTX 50 (Blackwell) | same paths as 89 |

An exe also runs on newer series than the one it was built for (it prints a note); an older GPU is refused with the
`--arch` to rebuild with.

## Build

```
python build.py
```

`build.py` finds or downloads everything it needs:

| Need | How it's found / installed |
|---|---|
| CUDA (nvcc, cudart, cccl, cuBLAS) | `--cuda DIR`, or an installed toolkit (`CUDA_PATH` / `nvcc` on PATH, ≥ 12.8 for sm_120). Otherwise it downloads NVIDIA's redistributable archives (~650 MB, sha256-checked) into `.deps/cuda-12.9.1/`. |
| Host C++ compiler | Windows: MSVC from Visual Studio 2022 Build Tools, found via vswhere. Without Visual Studio it offers a **portable MSVC**: just the x64 compiler and Windows SDK, unpacked from Microsoft's package feed into `.deps/msvc/` (~290 MB download, ~750 MB on disk, no install, no admin). This accepts the VS Build Tools license; pass `--accept-msvc-license` to skip the prompt. `--install-msvc` runs Microsoft's full installer instead (admin, ~3 GB). Linux: `g++`. |
| GPU series | `--arch` if given (see the table above), otherwise read from `nvidia-smi`, otherwise 120. |
| NVIDIA driver | Must already be installed (a driver supporting CUDA 12.9 or newer). |

The result is `cudalm.exe`, with the two cuBLAS DLLs copied next to it. Other options:

| Option | What it does |
|---|---|
| `--tools` | Also builds `judge.exe` and `teachgen.exe` (uses gcc if present, else MSVC). |
| `--python-deps` | Runs `pip install -r requirements.txt`. |
| `--dry-run` | Prints the plan without changing anything. |
| `--out NAME` | Uses a different exe name. |
| `--download-cuda` | Downloads CUDA even if an installed toolkit exists. |
| `--cuda-version X.Y.Z` | Picks a different redist version. |
| `--accept-msvc-license` | Downloads the portable MSVC without asking (for scripted builds). |

**Prebuilt binaries:** the `build` GitHub Action (`.github/workflows/build.yml`) builds every push on Ubuntu 24.04 and
Windows: the GPU build for sm_75 / 86 / 89 / 120 and the CPU build (`--cpu-arch haswell`, selftest run). The binaries
are in each run's artifacts, and tags `v*` attach them to the release. The Windows GPU exes need the cuBLAS DLLs
(`cublas-dlls-Windows`) next to them; the Linux ones need cuBLAS 12 (`libcublas.so.12`) on the library path. The
runners have no GPU, so only the CPU build is tested there.

### CPU build

```
python build.py --cpu                    (needs only g++ with OpenMP; Windows: MSYS2 mingw-w64)
```

This builds `cudalm_cpu.exe` from the same `cudalm.cu` with `-DCUDALM_CPU`. `cpu_rt.h` stands in for the CUDA runtime
and cuBLAS (it has a packed AVX2/FMA SGEMM). `cpu_kern.h` has OpenMP versions of every kernel, including blocked
flash attention with a fused backward. All commands, model files and data are shared with the GPU build. The fp16, FP8 and
tensor-core paths are GPU-only, so the CPU build always runs the fp32 path. It gives the same results as the GPU with
`CUDALM_FP16=0 CUDALM_FP8_GEMM=0 CUDALM_H16=0 CUDALM_TF32=0`: identical greedy text and identical eval loss, checked on the
~120M-parameter 32-expert reference checkpoint.

| `--cpu-arch` | Runs on |
|---|---|
| `native` (default) | the build machine (fastest; the exe may not run on other CPUs) |
| `haswell` | any x86-64 CPU with AVX2 + FMA (2013+) |
| `x86-64-v2` | CPUs without AVX2 (SSE fallbacks, ~3.5x slower) |

Speed on a 6-core i5-9400F: ~1.9k tok/s training the 10M `s8w` preset (B=8, T=1024), ~2k tok/s eval and ~16 tok/s
generation on that ~120M 32-expert top-2 model. That is fine for testing, evaluation, chat and small models. Real pretraining
still wants a GPU.

## Quick start

```
cudalm                                             (no arguments: menu with help text for every option)
cudalm data fetch v3chat text_chat 2e8             download ~200M tokens of chat data as .jsonl
cudalm data tokenizer mytok text_chat 16384        train a 16k byte-level BPE (+ canon.bin); optional [sample_mb] [maxdigits],
                                                     maxdigits 1 = numbers are spelled digit by digit (still a plain HF BPE)
cudalm data encode new chat text_chat mytok        -> data\chat\train.bin, val.bin, meta.json
runs\pretrain.bat mymodel chat                     the reference recipe (32-expert MoE, QLM, engram)
cudalm run mymodel "Hello" 128 0.7 40
bench\chatbench.bat mymodel
```

`python prep\fetch.py list` prints the available download profiles. `cudalm data fetch <file|folder> <out>` converts
your own parquet, json or jsonl files instead.

To finetune an existing model, encode the data with that model's own tokenizer. `cudalm data tokenizer-from <model> <out>`
(TUI: Data tools > Tokenizer from model) writes the tokenizer embedded in the model's `.bin` as a tokenizer folder
(tokenizer.bin + tokenizer.json + canon.bin), ready for `data encode`:

```
cudalm data tokenizer-from mymodel mymodel_tok
cudalm data encode new mysft text_sft mymodel_tok
cudalm train mymodel mysft 1
```

## CLI

```
cudalm new       <name> <preset> [experts]           preset "custom" = any shape: set CUDALM_D / _L / _H / _KV / _F
                                                     (base D160 L11 H5 KV1 F432 T2048; TUI New model > preset custom)
                                                     CUDALM_EMB_E=96: factorized embedding (V x 96 table + 96 x D projection,
                                                     state in .opt.fe; the .bin keeps the full V x D product for inference)
cudalm train     <name> <corpus> [epochs]
cudalm eval      <name> <corpus> [batches] [batch_size]
cudalm run       <name|model.bin> ["prompt"] [n] [temp] [topk]
cudalm chatbench <name> <bench.txt> [ngen] [temp] [topp] [reppen] [nsamp]
cudalm lmeval    <name> [all|core|ext|task,task,...] [n] [Tmax]
                                                     core = hellaswag,arc_easy,arc_challenge,piqa,lambada,arithmark
                                                     ext  = sciq,openbookqa,commonsense_qa,siqa,swag,blimp
cudalm lmeval-vs <A.items.tsv> <B.items.tsv>       paired per-item comparison of two lmeval dumps
cudalm lens      <name> <data_dir|"text"> [tokens=16384] [T=1024]
                                                     logit lens: the residual stream after the embedding, each attention
                                                     and each block, read out through the final norm + tied head (per-stage
                                                     CE, top-1, agreement with the full model, entropy; text mode adds a
                                                     grid of each stage's top-1 guess; CUDALM_LENS_OUT=<tsv>, CUDALM_LENS_COLS)
                                                     + tuned-lens columns when <model>.tlens exists
cudalm lens-tune <name> <data_dir> [steps=500] [tokens/step=8192] [T=1024]
                                                     tuned lens: one affine translator per stage (y = h + hA + b), trained
                                                     on train.bin to minimise KL(full model || readout); ~2 min for a
                                                     10M model; plot with scripts/lensplot.py <out.png> <table.tsv>...
cudalm quantize  <in> <out.bin> [q8|q4|q4n|fp16]
cudalm gguf      <name|model.bin> [q4n|q4|q8|fp16|f32] [tinylm|llama] [out.gguf]
cudalm hf        <name|model.bin> <dir> [fp32|bf16]   Hugging Face transformers folder (see below)
cudalm hfpub     <name> <user/repo> <recipe.json> [none|fp32|bf16|q8] [stage|preview|push]   Hugging Face Hub upload (see below)
cudalm logits    <name|model.bin> <ids.txt> <out.f32> full-vocab logits per line of token ids (CPU build = fp32 reference)
cudalm info      <name>
cudalm serve     <name> [port=8090]                  HTTP /completion for agentenv (continuous batching, CUDALM_SERVE_SLOTS;
                                                     "num_first":1 forces a number as the first sampled token)
                                                     and /logprob for scoring (see below)
cudalm monitor   [--port 8091] [--bind ip] [--token-file f]  read-only HTTP view of training runs: dashboard at /, JSON under /api/ (no GPU use)
cudalm remote    [--port 8092] [--bind ip] [--key-file f] | --new-key   the TUI over the network (client: tools\cudalmrc.c)
cudalm data      <fetch|tokenizer|encode|mix|info|canon> ...
cudalm help                                        all commands + every environment variable
```

### Remote TUI (`cudalm remote` + `tools\cudalmrc`)

Drive the TUI of the training machine from another computer's terminal. On the server (Windows 10 1809+, uses ConPTY):

```
cudalm remote --new-key        # writes <cudalm folder>\remote.key (prints only its fingerprint)
cudalm remote                  # listens on 0.0.0.0:8092
```

Copy `remote.key` to the client as `~/.cudalm/remote.key` (`%USERPROFILE%\.cudalm\remote.key` on Windows), build the
client (`gcc -O2 -o cudalmrc tools/cudalmrc.c`, plus `-lws2_32` on Windows; it builds on Linux and macOS too) and attach:

```
cudalmrc 192.168.0.10                 # session "main": started if new, else reattached and repainted
cudalmrc -s exp2 192.168.0.10         # another named session (its own TUI)
cudalmrc -l 192.168.0.10              # list sessions          cudalmrc --kill -s exp2 192.168.0.10   end one
cudalmrc -e "\e[B\r" -t 5 --plain -s main 192.168.0.10   # scripted: send keys, print the screen text
```

`Ctrl+]` detaches; the session (and any training started from it) keeps running, and a later attach from any client takes
it over. Stopping the server closes every session's console, which ends what runs in it, as closing a console window
would. Clients authenticate with HMAC-SHA256 over a random challenge (the key never crosses the network), but the
traffic is not encrypted: use it on a trusted LAN or through an SSH tunnel (`--bind 127.0.0.1` on the server). The
Windows firewall may ask to allow the new exe on first start.

Each new session runs the newest `cudalm<NN><x>.exe` in the server's folder (by build name, e.g. `cudalm23b.exe` over
`cudalm22z.exe`; arch-suffixed and CPU builds are skipped), so a new build is used by the next session without
restarting the server; `cudalmrc -l` shows each session's exe and the one new sessions get. `--exe <path>` pins one
build, `--exe self` the server's own.

### Scoring over HTTP (`serve` /logprob)

`cudalm serve` also answers `POST /logprob`, so a served model can be run on any loglikelihood-style benchmark
(multiple choice, perplexity) from another tool:

```
{"context": "Q: ... A:", "continuations": [" yes", " no"], "bos": 1, "tokens": 0, "top_logprobs": 0}
-> {"context_tokens": 7, "results": [{"logprob": -1.93, "tokens": 1, "bytes": 4, "is_greedy": true}, ...]}
```

- `continuation` (one string) or `continuations` (up to 64) are scored as log P(continuation | context). This matches
  `cudalm lmeval`: eot + context + continuation, each encoded separately, and the context is cut from the left to fit T.
  With FP8 off, scores do not depend on padding. For acc_norm, divide `logprob` by `bytes`.
- With no continuation, every context token is scored. This gives a rolling loglikelihood, or perplexity as
  exp(−logprob / tokens).
- `tokens:1` adds `token_logprobs` per token. `top_logprobs:k` (k ≤ 20) adds the k best alternatives at each position.
- `bos:0` drops the leading eot.

`scripts/logprob_bench.py` is a reference client. It reads lmeval-format TSV or JSONL `{"context","choices","gold"}`
and prints acc, acc_norm and the mean margin. If you also pass an lmeval items dump, it checks per-item agreement with
`cudalm lmeval`. On 300 items each of ARC-Easy, PIQA and ArithMark, acc_norm agreed on 300/300 items.

`cudalm lmeval` ends with the Open SLM intelligence index. Each component is normalised against chance,
N(s, c) = 100 × (s − c) ÷ (100 − c), using acc_norm: HellaSwag (c 25), ARC = mean of ARC-Easy and ARC-Challenge (c 25),
PIQA (c 50), ArithMark-3 (c 25, weight 0.65). Index = (HS + ARC + PIQA + 0.65 × ArithMark) ÷ 3.65. A task that wasn't
run drops out of both sums (at least two components needed), and scores below chance count as negative.

Near chance, accuracy is mostly noise, so `lmeval` also reports a **margin** per task: per item, the log-probability per
byte of the right answer minus the best wrong one (LAMBADA: log-probability per byte of the target word), averaged ± SE.
The **margin index** combines them with the same weights (× 100). `CUDALM_LMEVAL_ITEMS=<file>` writes every item's
margin and correctness; `cudalm lmeval-vs A.tsv B.tsv` pairs two such dumps item by item and prints, per task, the
accuracy flips each way and the mean margin change ± paired SE, then the margin-index change with its z. Treat |z| < 2
as no change.

The margin index also rises when a model just gets less confident, since a mean margin below zero shrinks with the
spread. So `lmeval-vs` prints two more lines: the **scale-free index** rescales B's margins per task to A's spread before
pairing (a copy with every margin × 0.7 scores 0), and the **accuracy index** is the paired II change from answers that
flipped. Compare models on the scale-free index; each task line shows the spread ratio that the margin change includes.

Training options are `CUDALM_*`, `QLM_*` and `NGRAM_*` environment variables (`cudalm help` lists them all).
`cudalm new` and `cudalm train` save the ones in effect to `models\<name>.bin.env`, so later commands don't need them
again. To stop a training run cleanly, create `models\<name>.bin.stop` (or press Ctrl+C in the menu).

**Epochs and stages.** `[epochs]` is how many passes over *the corpus you name* to train from now on. Training a model
that has been trained before (e.g. chat SFT on a pretrained base) starts a new **stage**: the warmup and the LR schedule
restart over the stage's steps, and sampling starts at epoch 0 of the new corpus. `models\<name>.bin.run` records the
stage (start/end iteration, corpus), so re-running the same command after a stop or crash finishes that stage instead
of adding more. A stage on a trained model defaults to a third of the from-scratch peak LR (re-warming a cooled-down
model to the full peak makes the grad norm blow up); set it with `CUDALM_LR` (1e-4 suits chat SFT) and the cooldown
share with `CUDALM_WSD_DECAY` (fraction of the stage). `CUDALM_ITERS=N` keeps the old behaviour: one schedule over
iterations 0..N of the model's whole life (`runs\sft.bat` uses it). `CUDALM_ITERS`, `CUDALM_WSD_DECAY`,
`CUDALM_REWARMUP` and `CUDALM_PERM_BASE` are per-run settings: they are not saved to `.bin.env`, and old `.bin.env`
files that contain them are ignored for those keys.

**Two-stage schedule (warmup + stable, then decay on a second corpus).** `CUDALM_STAGE` picks the stage's LR shape:
`wsd` (default: warmup, hold, decay over the last `CUDALM_WSD_DECAY`), `stable` (warmup, then hold the peak to the end
of the stage, no decay) or `decay` (a short warmup, then decay over the whole stage to `CUDALM_LR_MIN` x peak; with an
auto LR a decay stage keeps the full peak instead of the usual third). `CUDALM_DECAY_SHAPE` = `sqrt` (1-sqrt, default),
`linear` or `cosine`. Both are per-run settings. In the TUI they are on the Train form (LR schedule, peak LR, warmup,
decay frac, decay shape, LR floor), with a one-line LR plan under the form. Example:

```
set CUDALM_STAGE=stable& set CUDALM_WARMUP=1000& set CUDALM_LR=1e-3
cudalm train mymodel data\pretrain 1
set CUDALM_STAGE=decay& set CUDALM_WARMUP=10& set CUDALM_LR_MIN=0.02
cudalm train mymodel data\anneal 1
```

**Benchmarks during training.** `CUDALM_BENCH_EVERY=N` (TUI: Train > bench every; default 10000 since 20f, 0 turns it off) runs `lmeval` on the checkpoint saved
every N steps of the stage, and once more at the end. It runs in-process on the training weights and buffers
(no second copy of the model in VRAM; same scores as `lmeval`; `CUDALM_BENCH_CHILD=1` uses the old child process); training waits, and that time
is left out of tok/s. It prints the Open SLM index with per-task scores and appends a row to `models\<name>.bin.bench.tsv`.
By default it runs every task on its full set: core (HellaSwag, ARC-E, ARC-C, PIQA, LAMBADA, ArithMark) and ext (SciQ,
OpenBookQA, CommonsenseQA, SIQA, SWAG, BLiMP); ext roughly triples the bench time. `CUDALM_BENCH_TASKS`
(`core`, `ext` or a comma list) and `CUDALM_BENCH_N` (items per task) narrow it. Each bench also saves its per-item dump to
`models\<name>.bin.items\it<N>.tsv`, prints the paired comparison with the previous bench, and adds the margin index as
the last column of `bench.tsv`.

**Checkpoints.** `train` saves the model and its optimizer state (`.bin`, `.opt`, `.opt.mu`, `.opt.ng`, ...) every
`CUDALM_SAVE_MIN` minutes of wall clock (default 30), plus at every keep snapshot (`CUDALM_KEEP_EVERY`, copied as
`*_it<N>`) and every bench step, and at the end or on a stop. A 200M-parameter model writes ~1.6 GB per save, so the
interval is a trade between the work a crash costs and SSD wear. `CUDALM_SAVE_EVERY=N` saves every N steps instead.
Both are per-run settings (not stored in `<model>.bin.env`). Saves are atomic: every file of a set is written to a
`.tmp`, fsynced, and renamed only when the whole set succeeded. Muon momentum (`.opt.mu`) is stored as bf16 (fp32
files from older builds still load).

In the menu every command is a form (required fields are checked before Run). Its output is shown live and also
saved to `logs\<command>-<model>-<time>.log`, e.g. the chatbench log is the input for `bench\judgerun.bat`. Diagnostics
(selftest, decode / tokenizer / QLM checks) have their own submenu.

### Data

- **Folders:** every run creates `models\`, `data\`, `bench\` and `logs\` next to the exe if they are missing. Models
  are `models\<name>.bin` plus sidecars named after them (`.env`, `.opt*`, `.run`, `.bench.tsv`).
- **Corpus names:** bare names resolve under the data roots: `<exe>\data`, `<exe>\prep\data`, and any extra folders
  listed one per line in `data_roots.txt` next to the exe. Set `CUDALM_DATA_ROOTS` (`;`-separated) to replace all of them.
- **Input files:** `.jsonl`, `.json` or `.txt`. Accepted rows:
  - `text`;
  - chat `messages` / `conversations` (with optional `system`, `tools`);
  - alpaca-style `instruction` / `input` / `output`;
  - `content` / `code` / `markdown` / `body`.
- **Mixing:** `cudalm data mix <out> <train_tokens|0> <max_repeat> <val_tokens> <corpus> <weight> ...` mixes encoded
  corpora that share a tokenizer. Token counts (fetch, mix) accept `k` / `M` / `B` suffixes (`500M`, `1B`).
- **Templates (which columns become the document):** `--template` on `data fetch` (hf:, URL and convert), the
  `template` field in Download text / Convert files, and T in the Hugging Face preview.
  | Template | Result |
  | --- | --- |
  | empty | auto-detect: `text`, chat `messages`/`conversations`, instruction/answer pairs, `content`/`code` |
  | `text=title+body` | plain text, columns joined by a blank line (`col` alone = `text=col`) |
  | `user=question+context,assistant=answer` | one `<\|user\|>` / `<\|assistant\|>` exchange; several columns are joined |
  | `chat=conversation` | a list of turns (`role`/`content` or `from`/`value`) in any column, or one string already rendered with a chat template (below) |
  | `+ system=col`, `tools=col` | added to a chat or user/assistant template |

  **Chats rendered with another model's template** are split back into turns and re-rendered with cudalm's markers, so
  prompt masking works. In any text (auto, `text=`): ChatML (`<|im_start|>`, e.g. Qwen, MiniCPM), Llama-3
  (`<|start_header_id|>`), Gemma (`<start_of_turn>`), Mistral/Llama-2 (`[INST]`, `<<SYS>>`) and MiniCPM's older
  `<用户>`/`<AI>`. In chat columns also Alpaca (`### Instruction:` / `### Response:`), `USER:`/`ASSISTANT:` and
  `Human:`/`Assistant:` (line starts only). Text without a user and an assistant turn stays as it is. Roles `model`,
  `bot`, `ai` count as assistant, `developer` as system; content given as `[{type, text}]` parts is joined. Peek names
  the template it found, e.g. `chat (ChatML template) in 'text'`.

  **Q/A text → chat** (`CUDALM_DATA_QA=1` on `data encode`, TUI: Build corpus > Q/A -> chat): docs shaped
  `passage \n\nQuestion: q Answer: a \n\nQuestion: ...` (Ultra-FineWeb-L3 qa) become turns: user = passage + first
  question, assistant = its answer, then one user/assistant pair per question. A doc with an unanswered question stays
  plain text. For continued pretraining on such a corpus, train with `CUDALM_MASK_PROMPT=0` so the passages still count.

  `cudalm data peek <file|folder|hf:spec> [template]` prints the columns and the first rows exactly as the model will
  see them. The TUI editor shows the same live, with keys T text, P prompt + answer, C chat, S system, O tools, A auto.
- **Any Hugging Face dataset:** `cudalm data fetch hf:<user/dataset>[:config[:split]] <out> [tokens] [--template T]` downloads
  the hub's parquet files for that split, or the repo's own .parquet/.jsonl/.json files when the hub has no conversion.
  The config defaults to `default` and the split to `train`. Text is auto-detected the same way as Convert files:
  `text`, chat `messages`/`conversations`, instruction/answer pairs, or `content`/`code`/`markdown`/`body`.
  `--template` (or `@template` at the end of the spec) picks the columns instead (see Templates).
  - `cudalm data hf search <query>`: lists matching datasets.
  - `cudalm data hf info <user/dataset>`: lists configs and splits with row counts and sizes.
  - `cudalm data hf rows <user/dataset> [config] [split]`: shows the columns, what fetch will read, and the first rows.
  - In the TUI, **Browse Hugging Face** (top of Data tools) does the same interactively and fills in Download text.
  - Gated datasets need `HF_TOKEN`. Script-only datasets can't be read.
- **TUI Data tools:**
  - Each form shows a live panel: the resolved output folder, free space and estimated size, range checks, missing
    tokenizer/corpus, tokenizer mismatches, and outputs that already exist. Mix also shows a blend table with each
    corpus's share, the tokens it contributes and the repeats. F5 with problems asks before running.
  - Pickers show a tokenizer id (`tok 289cba`; equal ids mean an identical `tokenizer.bin`) and preview the
    highlighted corpus. The text picker lists folders under the data roots; Space marks several.
  - After a successful run, the output is filled into the next forms. Enter opens the next step, I shows info on
    the output, and L opens the log.
  - Canon map and Loss weights sit under "advanced". Build corpus `follow` appears with F2.
  - **Manage data folders** lists every folder under the roots with its type, size and date, and can open, show
    info, rename, or send one to the Recycle Bin. **Data roots** adds folders to `data_roots.txt` and removes them.
  - `cudalm tuicheck [model] ["Form:label=value" ...]` prints every form's command line and data panel without the UI.
- **Per-token loss weights (RL):** `cudalm data weights <corpus> <rows.jsonl>` writes `train.w` from each row's `"w"`
  (encode those rows with `val%=0 dedup=0` first). `data mix` carries it through (1.0 for corpora without one), and
  `CUDALM_TOKW=1` trains with it: negative weights push failed rollouts down until their p < `CUDALM_NEG_PMIN`.
- **Python:** `cudalm data fetch` runs `prep\fetch.py` with `py -3`. Override it with `CUDALM_PYTHON`. `HF_TOKEN`
  is sent when set (needed for gated datasets).

### GGUF export

`cudalm gguf <name> [type] [target]` runs `export\bin2gguf.py` (python + numpy, `CUDALM_PYTHON` applies) with the
model's saved `.env`, so MoE top-k is recorded. `type` uses the quantize modes: q4n/q4/q8 quantize an fp32 model first,
fp16/f32 keep floats; a quantized model exports as its own type.

- `tinylm` (default, type default q4n): exact. Keeps top-k routing, router bias and the ngram/engram memory.
- `llama` (type default q8; q8|fp16|f32): stock llama.cpp `deepseek` arch. Routes top-1 and drops ngram/engram, so it is lossy.

### Hugging Face export

`cudalm hf <name> <dir> [fp32|bf16]` writes a transformers folder with a custom `cudalm` architecture
(`trust_remote_code=True`). The folder holds `model.safetensors`, `config.json`, `generation_config.json`, the
tokenizer (`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, made by `export\tltk2hf.py` with
`CUDALM_PYTHON`), the modeling code copied from `export\hf\`, and a `README.md` model card. The model is loaded the way
`run` does it (`.env`, `.opt.ng`, `.opt.t1`), so the n-gram table is written as rendered floats for every qtype.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(d, trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True, dtype="float32")
ids = tok.apply_chat_template([{"role": "user", "content": "Hi"}], add_generation_prompt=True, return_tensors="pt")
out = m.generate(ids, max_new_tokens=64, stop_strings=["<|user|>"], tokenizer=tok)
```

- **Covered:** GQA, RoPE, sliding window + full layers, MoE (softmax gate, top-k per layer, per-slot router bias),
  attention output gate, hashed n-gram table (bigram/trigram, q4 or fp32, optional gate), value residual. `hf` refuses
  what the port lacks: looped layers, UniPool, sparse engram, canon layers, shared expert, `CUDALM_ROUTER_PRE`,
  `CUDALM_ROUTE_MODE`, factorized embedding.
- **Checks:** `export\hf_tokcheck.py` (tokenizer ids and decode vs cudalm) and `export\hf_check.py <cudalm_cpu.exe>
  <model.bin> <workdir> [--val val.bin]...` (needs torch + transformers 5.x). hf_check exports the model, then compares
  the HF model with `cudalm logits` from the CPU build, the fp32 reference: fp32 logits (max |Δ| ≤ 1e-3, argmax equal),
  greedy decoding with and without the KV cache (including across the sliding window), the chat template, and bf16
  (top-1 agreement ≥ 99.5% where the fp32 top-2 margin is ≥ 0.1, mean KL ≤ 5e-3). A MoE token whose router scores tie
  exactly can pick a different expert in each implementation; hf_check skips a sequence from such a tie on
  (`export\hf_diag.py` shows the gaps).
- **lm-evaluation-harness:** the export runs as an `hf` model. `export\lmeval\arithmark3.yaml` adds ArithMark 3.0 as
  task `arithmark3`. `cudalm lmeval` starts every sequence with EOT, but lm-eval adds no BOS by default; to score the
  way cudalm does, make a tokenizer copy that prepends EOT (`python export\lmeval\eot_tokenizer.py <dir> <dir>\tok_eot`)
  and pass it with `add_bos_token=True`:

  ```
  lm_eval run --model hf --model_args pretrained=<dir>,tokenizer=<dir>\tok_eot,add_bos_token=True,trust_remote_code=True,dtype=float32
      --tasks hellaswag,arc_easy,arc_challenge,piqa,lambada_openai,arithmark3 --include_path export\lmeval
      --device cuda:0 --batch_size 32 --log_samples --output_path <out>
  ```

  lm-eval's `acc_norm` divides by the characters of the choice, while cudalm divides by its UTF-8 bytes. So
  `acc_norm` can differ by a few tenths, even when every log-likelihood matches. `export\lmeval\compare.py
  <items.tsv> <bench_dir> <out>...` re-scores lm-eval's logged samples by bytes. It then compares them item by item
  with a `CUDALM_LMEVAL_ITEMS=<items.tsv> cudalm lmeval <model> all` dump. On a 200M-parameter MoE checkpoint with the EOT tokenizer,
  ≥ 99.9% of picks agree, the per-item margins correlate at 1.000, and the index is 14.10 byte-normalised (13.99 with
  lm-eval's `acc_norm`) vs cudalm's 14.08. Without EOT it is 13.69, and 91–98% of picks agree.

### Publishing to the Hugging Face Hub (`export\hfpub.py`)

`hfpub.py` stages a checkpoint and a filled-in model card, and uploads them only when asked:

```
python export\hfpub.py <model> <user/repo> --recipe <recipe.json> [--name N] [--hf fp32|bf16|q8] [--check cudalm_cpu.exe]
                        [--ext] [--no-opt] [--rebench] [--rerun] [--preview] [--prune] [--push] [--private]
```

- It copies (hard-links) `<model>.bin`, `.bin.env` and `.bin.opt*` into `hfpub\<name>\<name>\`, renamed to the card
  name. `--no-opt` leaves out the optimizer state.
- `--hf` adds a transformers export at the repo root (`cudalm hf`; `q8` also runs `hf_q8.py` and uploads only the int8
  weights). `--check` runs `hf_check.py` against a CPU build first.
- It fills `export\hfpub\card.md` (`{{key}}` slots). Generated: front matter, file list with sizes, the benchmark table
  (`lmeval core`, or all 12 tasks with `--ext`, plus the comparison rows named in the recipe from
  `export\hfpub\scores.json`, best per column in bold, density = II / sqrt(active M × total M)), the spec table from
  `cudalm info`, the training table (a stage with `"run": "auto"` reads `<model>.bin.run` and the LR from `.env`),
  sample outputs from `cudalm run`, and usage. Hand-written in the recipe JSON (which may `"include"` a shared one):
  title, intro, images, dataset lists, earlier stages, example prompts.
  Start from `export\hfpub\recipes\example.json`. Your recipes and `scores.json` stay local (git-ignored).
- lmeval results and examples are cached in `hfpub\_work\<name>\` (`--rebench`, `--rerun` redo them).
- `--preview` (read-only, no login) compares the staging folder with the live repo by hash: each file is NEW, CHANGED,
  same (skipped by the upload), RENAMED (its data is already on the Hub under another name, so nothing is transferred),
  or remote-only (kept, or DELETE with `--prune`); it prints the upload size and writes the README diff to
  `hfpub\_work\<name>\README.diff`. `--push` prints the same plan, then uploads it as one commit.
- `cudalm hfpub <name> <user/repo> <recipe.json> [none|fp32|bf16|q8] [stage|preview|push] [--ext --prune ...]` runs it
  with the same exe, and the menu has it as **Publish to HF** (next to Export GGUF; push asks y/N first).
- Without `--push` it stops after staging so you can read `hfpub\<name>\README.md`. `--push` needs `hf auth login`,
  creates the repo if needed (`--private`), uploads the folder, and adds the model's row to `scores.json`.

## Layout

| Path | What |
|---|---|
| `cudalm.cu` | Engine: model, training, eval, sampling, chatbench, quantize, CLI |
| `qlm.cuh` | 4-bit weights + integer AdamW (QLM) |
| `cpu_rt.h`, `cpu_kern.h` | CPU build only: CUDA runtime/cuBLAS stand-in (AVX2 SGEMM) and OpenMP/AVX2 kernels |
| `tui.cuh` | Console menu (Windows) |
| `net.cuh` | Sockets, threads and JSON helpers for `serve` and `monitor` (Windows and Linux) |
| `monitor.cuh` | `cudalm monitor`: read-only HTTP view of training runs (status files, logs, benches, NVML) |
| `remote.cuh`, `remote.h` | `cudalm remote`: TUI sessions in pseudo consoles served over TCP; `remote.h` = wire format + HMAC-SHA256 shared with the client |
| `tools\cudalmrc.c` | Remote TUI client (Windows, Linux, macOS) |
| `monitor.html` | The monitor's dashboard page; `python embedhtml.py` regenerates `monitor_html.h` from it |
| `data.cuh` | `cudalm data`: BPE trainer, encoder, mixer, canon map (CPU, Windows) |
| `uniclass.h` | Unicode tables for the GPT-2 pre-tokenizer regex |
| `build.py` | Toolchain download and build (`--cpu` for the CPU build) |
| `prep\fetch.py` | Hugging Face downloads and parquet/json → jsonl conversion (called by `cudalm data fetch`) |
| `prep\legacy\` | Older Python corpus builders (numpy + `tokenizers`); kept for reference |
| `runs\` | Reference recipe: `refenv.bat` (model env), `pretrain.bat`, `sft.bat` (chat SFT continuing a base model) |
| `bench\chatbench.txt`, `chatbench.bat`, `bench\chatbench_v2.txt` | Chat benchmark: 118 multiple-choice + 24 open-generation prompts (v2 expanded) |
| `bench\judge.c`, `judgerun.bat` | Coherence judge: scores chatbench replies with any instruct GGUF via llama-server (`JUDGE_GGUF`, `LLAMA_SERVER`) |
| `bench\lmeval_prep.py` | Converts HellaSwag (val), ARC-Easy and ARC-Challenge (test), PIQA (val), LAMBADA (OpenAI test) and ArithMark 3.0 (AxiomicLabs, 1000 arithmetic word problems) into the `cudalm lmeval` .tsv files (lm-eval-harness prompts); `cudalm lmeval` reads them from `CUDALM_BENCH_DIR` (default `<exe dir>\bench`) and runs it to download + convert them when a task file is missing |
| `bench\gemmbench.cu` | MoE expert-GEMM micro-benchmark |
| `teach\teachgen.c`, `teachrun.bat` | Synthetic teacher data from llama-server instances (`TEACHER_GGUF`, `LLAMA_SERVER`) |
| `teach\teachtok.c` | Teacher jsonl → train/val token bins with the model's tokenizer (special tokens matched literally) |
| `agent\agentenv.c` | Agent evals against `cudalm serve` (or a teacher server): tool use, code pass@k, task generation |
| `export\bin2gguf.py` | Model `.bin` → GGUF (needs numpy) |
| `export\hf\`, `export\tltk2hf.py` | Hugging Face export: `cudalm` transformers model code and the TLTK → `tokenizer.json` converter (used by `cudalm hf`) |
| `export\hf_check.py`, `hf_tokcheck.py`, `hf_diag.py` | Checks of the HF export against the CPU build (logits, greedy decoding, bf16, tokenizer) |
| `export\lmeval\` | lm-evaluation-harness helpers: ArithMark 3.0 task, EOT-prefix tokenizer, per-item comparison with `cudalm lmeval` |

## Recipe notes

- **`runs\pretrain.bat`:**
  - preset `s8w`: 32 experts, top-2;
  - batch 16, LR 7e-4, WSD;
  - QLM 4-bit;
  - a q4 sparse engram on layers 1 and 4.
  - If 20 steps in a row are non-finite, the trainer exits with code 3, and the script resumes from the last checkpoint.
- **`runs\sft.bat base sft chat_corpus <base_iters> <sft_iters>`:** copies the base model, re-warms to LR 1e-4, and
  decays over the last 40% of the SFT steps. `<base_iters>` is the base run's final iteration.
- **Default optimizer (since 20d): Muon + fp32 AdamW, QLM off.** An optimizer sweep on a small D=192 model
  (262M tokens of v3pre, from scratch) gave val loss 3.873 for the old QLM recipe at LR 2e-4, 3.277 for fp32 AdamW at
  4.8e-3 and 3.235-3.239 (2 seeds) for Muon at 1.2e-3. The width-based default LR is therefore 6x the old QLM table
  with Muon and 24x with plain AdamW (`CUDALM_MUON=0`); widths other than 192 use the same factor untested. Muon
  turns itself off (AdamW) for QLM, per-layer-layout and looped models unless `CUDALM_MUON=1` is set explicitly.
  Both choices are pinned in `<model>.bin.env`, so older QLM models keep training as QLM.
- **Gradient accumulation:** `CUDALM_ACCUM=k` runs k micro-batches of `CUDALM_BATCH` per optimizer step: the same
  update as one batch of k×B, for models whose batch doesn't fit (e.g. looped ones). It is pinned in
  `<model>.bin.env`; keep it fixed within a stage, since steps per epoch depend on it.
- **Resume checks:** resuming a model past iter 0 refuses a missing or short sidecar (`.ng`, `.t1`, `.x1`) or a
  wrong-size optimizer state rather than restarting that state from init (`CUDALM_SIDECAR_RESET=1`,
  `CUDALM_OPT_PARTIAL=1` override), and continues a stage's data order when the batch or accum changed
  (`CUDALM_RESUME_ANY=1` accepts a shifted order when it cannot).
- **Optimizer knobs:** `CUDALM_B1` (0.9), `CUDALM_B2` (0.99; 0.95 with QLM), `CUDALM_WD` (0.1, AdamW, Muon and QLM),
  `CUDALM_LR_MIN` (0.1: end of the WSD/cosine decay as a fraction of peak). In the sweep, B2 0.98/0.99, WD 0.05/0.2
  and LR_MIN 0 all landed within 0.011 of the defaults.
- **Looped layers** (`CUDALM_LOOP=a-bxk`, e.g. `1-4x2`): layers a..b run k times with shared weights, so a 6-layer
  model runs at depth 10 with the same matrices. Each repeat pass gets its own norm gains (2·D floats per repeated
  layer, stored after all other weights). Put it in `<model>.bin.env` of an existing fp32 checkpoint: the first load
  copies the repeat norms from the shared layers and its QLM state resumes. The header keeps the physical depth, so
  a looped checkpoint needs `CUDALM_LOOP` to load. With `CUDALM_ATTN_GATE`, each repeat pass gets its own gate,
  copied from its shared layer on that first load. Not combinable with QLM_FUSED, LR_BOOST_LAYERS, SHARED_F, CANON or
  quantize (Muon works since 20k). A looped model needs more lmeval memory: lower `CUDALM_LMEVAL_N` (default 16384). `CUDALM_LOOP_RAND=1` trains with a random pass count 1..k per step (recurrent-depth
  training); `CUDALM_LOOP_K=n` runs only the first n passes, e.g. to eval one checkpoint at several depths.
- **Measuring SFT:** use `bench\chatbench.bat` (accuracy) and `bench\judgerun.bat` (coherence). Validation loss alone
  is a poor guide.
- **Speed switches:** each of these is on by default and has an off switch for A/B runs. On a 5060 Ti, a ~10M top-1 model went from
  254k to 294k tok/s and s8w (top-2) from 108k to about 120k. A 200M MoE (top-3, head dim 32, no stash) went from 33.0k to
  45.6k tok/s.
  - `CUDALM_TOP1_OLD=1`: runs top-1 on its old fp32 path. By default top-1 runs as top-K with K=1, which uses bf16 fused experts.
  - `CUDALM_MOE_GPERM=0`: builds the expert permutation on the host. By default the GPU builds it with the same stable order.
  - `CUDALM_MOE_MERGE=0`: runs the top-K passes separately. By default they run as one grouped pass of K×N rows, for any
    K and with or without `CUDALM_MOE_STASH` (about 0.5 GB more VRAM on that 200M MoE).
  - `CUDALM_SWF=0`: computes the expert W13 GEMM with cuBLAS and SwiGLU as a separate pass, instead of one fused kernel.
  - `CUDALM_SWB=0`: without the stash, recomputes the expert forward in the backward instead of the fused expert backward
    kernel (W13 and W2ᵀ products, SwiGLU backward and the gate gradient in one pass).
  - `CUDALM_SW_RASTER=0`: runs the fused expert kernels' tiles in the old order (row tile fastest) instead of all
    column tiles of a row tile back to back.
  - `CUDALM_MOE_STASH=0`: no per-layer bf16 gate/up stash, so every MoE layer recomputes X·W13 in the fused backward.
    By default as many layers as free VRAM allows keep it (bit-identical); `CUDALM_MOE_STASH_L=n` caps the count.
  - `CUDALM_FA32=0`: runs head dim 32 on the older wmma attention kernels instead of the FA2 ones.
  - `CUDALM_MUON_BF16=0`: runs Muon's Newton-Schulz iterations in fp32 instead of bf16 (fp32 accumulate).
  - `CUDALM_FA_CP=0`: turns off the cp.async tile prefetch in the FA2 attention kernels.
  - `CUDALM_LRS_KEEP=0`: makes the LR scaler retrain the steps of the ×1.0 arm instead of keeping it.
  - `CUDALM_CH_ROWS`: sets the head row chunk. It defaults to 2048; 8192 was slower.
  - `CUDALM_NOSYNC`: on by default on Linux.
