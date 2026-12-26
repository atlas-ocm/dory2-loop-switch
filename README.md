# Dory2 Loop Switch

Choose the number of recurrent passes for the next Dory2.0-4B reply in Llama Chat or send `recurrent_depth` to `/v1/chat/completions`. The same `llama-server` process keeps the weights loaded. Changing the loop count changes the model computation. The reasoning token budget is a separate setting.

This is a source patch for [shan18/llama.cpp, nemotron-academia at 957aeb2e512bf105175ef5992d61d4e1842c9755](https://github.com/shan18/llama.cpp/commit/957aeb2e512bf105175ef5992d61d4e1842c9755). It depends on the Dory implementation in that commit. Use the exact revision below even if the branch moves.

## Build

Start at the root of this repository. The example targets a GTX 1080 Ti (SM 6.1) in an x64 Visual Studio 2022 Developer PowerShell with Git, CMake, NMake, CUDA 12.8, Node.js 22.20 and npm 11.6. Use an empty build directory. The C compiler flag avoids an incompatible Windows thread throttling API in the base CPU backend.

```powershell
$base = '957aeb2e512bf105175ef5992d61d4e1842c9755'
git clone --branch nemotron-academia --single-branch https://github.com/shan18/llama.cpp.git llama
git -C llama checkout --detach $base
git -C llama apply --check --whitespace=error-all ../dory2.patch
git -C llama apply --whitespace=error-all ../dory2.patch

Push-Location llama/ui/lib/demo
npm ci
Pop-Location
Push-Location llama/ui/apps/chat
npm ci --legacy-peer-deps
npm run check
npm run build
Pop-Location

$flags = @('-G', 'NMake Makefiles', '-DCMAKE_BUILD_TYPE=Release',
    '-DCMAKE_C_FLAGS=/D_WIN32_WINNT=0x0601', '-DGGML_CUDA=ON',
    '-DCMAKE_CUDA_ARCHITECTURES=61', '-DLLAMA_BUILD_UI=OFF',
    '-DLLAMA_USE_PREBUILT_UI=OFF', '-DLLAMA_OPENSSL=OFF',
    '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF')
cmake -S llama -B build @flags
cmake --build build --target llama-server
```

Build the chat app **before** the server. CMake picks up the freshly built `ui/apps/chat/dist` first. The two UI flags disable a second npm build and downloading a stock UI. Check the build output for the local asset directory and a nonzero embedded asset count.

## Run

Obtain a compatible four-loop GGUF separately. See the [NVIDIA model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF) for the model terms. Set `DORY_GGUF` to the model filename in your environment.

```powershell
./build/bin/llama-server.exe -m "$env:DORY_GGUF" --alias dory --host 127.0.0.1 --port 8080 -np 1 -c 2048 -ngl 999 -fa on -ctk q8_0 -ctv q8_0
```

Open [Llama Chat](http://127.0.0.1:8080/). Use the **Recurrent depth** menu next to the model to choose 1, 2, 3 or 4 loops. Choose before sending the message. The selection is stored with the conversation.

## API

`GET /props` advertises `"recurrent_depth": {"default": 4, "max": 4}` for the tested model. In a second terminal, send the same prompt with different depths.

```sh
for depth in 1 4 1; do
  curl -fsS http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"dory","messages":[{"role":"user","content":"What is 7 times 8?"}],"temperature":0,"max_tokens":32,"recurrent_depth":'"$depth"'}'
done
```

Omit the field to use the loaded depth on that request. An explicit value must be a JSON integer from 1 through the loaded depth. Zero, fractions, strings, booleans, null and out-of-range values return HTTP 400. A startup override such as `--override-kv dory2.num_loops=int:2` limits this server to two passes. Leave the four-loop metadata intact for the full menu.

For diagnostics, add `"verbose":true` to a non-streaming request and inspect `__verbose.generation_settings.recurrent_depth`. With server verbosity `-lv 5`, the `dory2 graph` line counts completed loop blocks during graph construction. Graph reuse can skip that line. Debug output can contain prompts, so use synthetic inputs and keep logs private.

## State and limits

- The context reserves the full loaded depth. Choosing one loop does not shrink the allocated cache. The output layers keep their original virtual indices.
- Batches and RAM prompt-cache entries distinguish depths. Switching away from a live prefix clears its sequence state and checkpoints unless a compatible saved prefix is restored. Expect prompt processing to repeat when switching.
- Disk prompt caches and saved slot files lack a depth tag. With `--cache-disk` or `--slot-save-path` configured, the UI hides the control and requests for a different depth fail.
- Test scope is one model, one slot, text chat and CUDA. Concurrent clients, router mode, speculative decoding, other cache layouts, other quantizations and other GPUs are unverified.

## Reproduce the comparison

Use Python 3.12 or later and the same PowerShell session as the build. The reference uses the unmodified source at the pinned commit. The script starts and stops its own servers on loopback ports.

```powershell
git -C llama worktree add --detach ../reference $base
cmake -S reference -B build-ref @flags
cmake --build build-ref --target llama-server
python compare.py build-ref/bin/llama-server.exe build/bin/llama-server.exe "$env:DORY_GGUF"
```

The reference starts a fresh process for each fixed `dory2.num_loops` override. The patched server receives the same greedy prompt at depths 1, 4, 1, 2, 3 and then with the field omitted. The test repeats this sequence with the RAM prompt cache disabled and enabled. It checks the generated token IDs, returned log probabilities and top three candidates, graph depth, model load count and invalid inputs.

## Verified case

Windows x64, GTX 1080 Ti, driver 581.57, CUDA 12.8.93, MSVC 19.44, Q4_K_M with per-loop KV. The GGUF SHA-256 was `33307a1f504e671e48f767085a88b8af4ed665bbd2309f512212823f8fc4cae5`. The reference reported 52, 76, 100 and 124 virtual layers respectively. All runs offloaded 53/53 layers.

| RAM prompt cache | Requested depth | Observed graph depth | Cached prefix tokens | Exact matches |
| --- | --- | --- | --- | --- |
| Disabled | 1, 4, 1, 2, 3, omitted | 1, 4, 1, 2, 3, 4 | 0, 0, 0, 0, 0, 0 | 6/6 |
| 512 MiB | 1, 4, 1, 2, 3, omitted | 1, 4, 1, 2, 3, 4 | 0, 0, 27, 0, 0, 0 | 6/6 |

Each row used one process with one model load. For each request the 16 generated token IDs and the complete returned top-three log probability records matched the fixed-depth reference exactly. Both rows rejected all eight invalid inputs with HTTP 400. These results cover the included prompt and settings. They do not measure throughput or answer quality.

The commands above describe a standard build. In the test environment, named pipe restrictions required running CMake's compile commands in parallel before the NMake link, skipping Vite's network-drive lookup and running the installed esbuild synchronously with file-backed I/O. The source lockfiles were unchanged. The chat app passed the Svelte type check and the server embedded the locally built assets.

## Credits and license

Dory support comes from [Shantanu Acharya's development branch](https://github.com/shan18/llama.cpp/tree/nemotron-academia). See also [llama.cpp PR #32766](https://github.com/ggml-org/llama.cpp/pull/32766). The request-time switch is maintained by [atlas-ocm](https://github.com/atlas-ocm). The original MIT notices are included in [LICENSE](LICENSE) and [LICENSE-UI](LICENSE-UI). Model files and their licenses are separate.
