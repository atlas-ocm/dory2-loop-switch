"""Compare one live Dory server with four unpatched, fixed-depth processes."""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import time
import uuid


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def request(port, path, body=None, status=200):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        conn.request("GET" if body is None else "POST", path,
                     None if body is None else json.dumps(body),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.loads(response.read())
        require(response.status == status,
                f"{path} expected {status}, got {response.status}: {data.get('error')}")
        return data
    finally:
        conn.close()


@contextmanager
def server(exe, model, fixed=None, ram=0, *, extra=()):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [str(exe.resolve()), "-m", str(model.resolve()), "--alias", "dory",
           "--host", "127.0.0.1", "--port", str(port), "-np", "1", "-c", "2048",
           "-b", "256", "-ub", "256", "-ngl", "999", "--fit", "off", "-fa", "on",
           "-ctk", "q8_0", "-ctv", "q8_0", "--cache-ram", str(ram),
           "--no-warmup", "-lv", "5", *extra]
    if fixed is not None:
        cmd.extend(["--override-kv", f"dory2.num_loops=int:{fixed}"])
    with tempfile.NamedTemporaryFile(delete_on_close=False) as out:
        path = Path(out.name)

        def log():
            return path.read_text(encoding="utf-8", errors="replace")

        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    if request(port, "/health").get("status") == "ok":
                        break
                except (OSError, RuntimeError, http.client.HTTPException):
                    time.sleep(0.2)
            else:
                raise RuntimeError("startup failed\n" + log()[-1400:])
            startup = log()
            require("CUDA0" in startup and re.search(r"offloaded (\d+)/\1 layers to GPU", startup),
                    "full CUDA offload not confirmed")
            if fixed is not None:
                require(re.search(r"Using metadata override .*'dory2.num_loops' =", startup),
                        "fixed override not observed")

                def count(key):
                    match = re.search(r"dory2\." + key + r"\s+u32\s+= (\d+)", startup)
                    require(match, f"missing layer metadata: {key}")
                    return int(match[1])

                layers = (count("input_layer_count") + fixed * count("recurrent_layer_count")
                          + count("output_layer_count"))
                require(re.search(r"n_layer_all\s+= " + str(layers) + r"\b", startup),
                        f"expected {layers} virtual layers for depth {fixed}")
                print(f"verified virtual layers={layers}", flush=True)
            print(f"pid={proc.pid} fixed={fixed} cache-ram={ram}", flush=True)
            yield port, log
            require(proc.poll() is None, "server process exited")
            require(log().count("loaded meta data with") == 1, "expected exactly one weight load")
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=30)


PROMPT = "Write a Python function that returns the squares of the first ten positive integers."
BODY = {"model": "dory", "messages": [{"role": "user", "content": PROMPT}],
        "seed": 42, "temperature": 0, "max_tokens": 16, "stream": False,
        "cache_prompt": True, "return_tokens": True, "verbose": True,
        "logprobs": True, "top_logprobs": 3}
CHAT = "/v1/chat/completions"


def sample(port, log, depth=None, *, switched=False, cache="cold", loaded=4):
    start = len(log())
    body = BODY.copy()
    if depth is not None:
        body["recurrent_depth"] = depth
    data = request(port, CHAT, body)
    cached = data["usage"]["prompt_tokens_details"]["cached_tokens"]
    # One synchronous request at a time. Never use a process-wide restore marker.
    window = log()[start:]
    if cache == "cold":
        require(cached == 0, f"unexpected prefix reuse: {cached}")
        require("__TEST_TAG_PROMPT_CACHE_DISK_LOAD__" not in window, "unexpected disk load")
    elif cache != "optional":
        require(cached > 0, f"{cache}: expected positive cached_tokens, got {cached}")
    if cache in ("ram", "disk") or (cache == "optional" and cached):
        require("__TEST_TAG_PROMPT_CACHE_RESTORE__" in window, f"{cache}: missing restore marker")
    if cache == "disk":
        require("__TEST_TAG_PROMPT_CACHE_DISK_LOAD__" in window, "missing disk load")
    if cache in ("disk", "slot"):
        require("clearing cache for recurrent depth change" not in window, "restored prompt discarded")
    detail = data["__verbose"]
    tokens = detail["tokens"]
    probs = data["choices"][0]["logprobs"]["content"]
    require(len(tokens) == len(probs) == BODY["max_tokens"], "incomplete token trace")
    require(all(len(t["top_logprobs"]) == 3 for t in probs), "missing alternatives")
    if switched:
        expected = depth if depth is not None else loaded
        actual = detail["generation_settings"]["recurrent_depth"]
        require(actual == expected, f"server reported {actual}, expected {expected}")
        graphs = re.findall(r"dory2 graph: loops=(\d+) tokens=(\d+)", window)
        require(graphs and all(int(k) == expected for k, n in graphs), f"unexpected graphs: {graphs}")
        if cache == "cold":
            require(any(int(n) > 1 for k, n in graphs) and any(int(n) == 1 for k, n in graphs),
                    "missing prefill or decode graph")
        print(f"requested={depth} graph={actual} cached={cached}", flush=True)
    return tokens, probs


def persistence(writer, reader, model, refs, mode, saved_override, other_override):
    """Write in one process, then restart at a mismatched and a matching depth."""
    saved_depth = saved_override or 4
    disk = mode == "disk"
    slot = {"filename": "dory.bin"}
    tmp = Path(tempfile.gettempdir()) / f"dory-{uuid.uuid4().hex}"
    tmp.mkdir()
    try:
        # Fit one Q4_K_M prompt with its checkpoints, then force eviction with two other prompts.
        extra = ("--cache-disk", tmp, "--cache-disk-min-tokens", "1") if disk else ("--slot-save-path", tmp)
        ram = 160 if disk else 0
        print(f"{mode} saved_depth={saved_depth} writer={'current' if writer == reader else 'legacy'}", flush=True)
        with server(writer, model, saved_override, ram, extra=extra) as (port, log):
            require(sample(port, log, switched=True, loaded=saved_depth) == refs[saved_depth],
                    "writer trace mismatch")
            if disk:
                for message in ("Say hello.", "Which animal is blue?"):
                    request(port, CHAT, dict(BODY, max_tokens=3, messages=[{"role": "user", "content": message}]))
                require(any(tmp.glob("*.cache")), "no disk eviction, check RAM limit")
            else:
                saved = request(port, "/slots/0?action=save", slot)
                require(saved["n_saved"] > 0, "empty saved slot")

        for fixed in (other_override, saved_override):
            loaded = fixed or 4
            compatible = loaded == saved_depth
            with server(reader, model, fixed, ram, extra=extra) as (port, log):
                require("recurrent_depth" not in request(port, "/props"), "switch exposed with persistence")
                error = request(port, CHAT, dict(BODY, recurrent_depth=1), 400)
                require("persistence" in error["error"]["message"], "unrelated depth rejection")
                if not disk:
                    start = len(log())
                    restored = request(port, "/slots/0?action=restore", slot, 200 if compatible else 400)
                    if not compatible:
                        require("Unable to restore slot" in restored["error"]["message"]
                                and "mismatched layer count" in log()[start:], "unrelated slot rejection")
                    else:
                        require(restored["n_restored"] == saved["n_saved"], "incomplete slot restore")
                result = sample(port, log, switched=True, cache=mode if compatible else "cold", loaded=loaded)
                require(result == refs[loaded], f"{mode} trace mismatch at loaded depth {loaded}")
    finally:
        shutil.rmtree(tmp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("patched", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--persistence", action="store_true", help="exercise disk and slot restarts")
    parser.add_argument("--legacy", type=Path, help="also test files written by the previous patched server")
    args = parser.parse_args()
    if args.legacy and args.legacy.samefile(args.patched):
        parser.error("--legacy must be a separate build of the previous revision")
    with args.model.open("rb") as f:
        print("model SHA-256", hashlib.file_digest(f, "sha256").hexdigest(), flush=True)
    refs = {}
    for depth in range(1, 5):
        with server(args.reference, args.model, depth) as (port, log):
            refs[depth] = sample(port, log)
    require(len({json.dumps(x, sort_keys=True) for x in refs.values()}) == 4,
            "reference traces do not distinguish all depths")
    for ram in (0, 512):
        with server(args.patched, args.model, ram=ram) as (port, log):
            cap = request(port, "/props")["recurrent_depth"]
            require(cap == {"default": 4, "max": 4}, f"unexpected limits: {cap}")
            # Only the return to 1 must hit. The earlier 4 may have been evicted.
            for depth, reuse in ((1, "cold"), (4, "cold"), (1, "ram"),
                                 (2, "cold"), (3, "cold"), (None, "optional")):
                effective = depth or cap["default"]
                result = sample(port, log, depth, switched=True, cache=reuse if ram else "cold")
                expected = refs[effective]
                require(result[0] == expected[0], f"token mismatch at {depth}")
                require(result[1] == expected[1], f"logprob mismatch at {depth}")
            for bad in (0, -1, 5, 2**32 + 1, 1.5, "2", True, None):
                error = request(port, CHAT, dict(BODY, recurrent_depth=bad), 400)
                require("recurrent_depth" in str(error["error"]), "unrelated error")
            print("eight invalid inputs rejected", flush=True)
    if args.persistence or args.legacy:
        for writer in (args.patched, args.legacy):
            if writer is None:
                continue
            for mode in ("disk", "slot"):
                for saved, other in ((None, 2), (2, None)):
                    persistence(writer, args.patched, args.model, refs, mode, saved, other)
    print("All comparisons passed.")


if __name__ == "__main__":
    main()
