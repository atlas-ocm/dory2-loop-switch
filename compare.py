"""Compare one live Dory server with four unpatched, fixed-depth processes."""
import argparse
from contextlib import contextmanager
import hashlib
import http.client
import json
from pathlib import Path
import re
import socket
import subprocess
import tempfile
import time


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
def server(exe, model, fixed=None, ram=0):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [str(exe.resolve()), "-m", str(model.resolve()), "--alias", "dory",
           "--host", "127.0.0.1", "--port", str(port), "-np", "1", "-c", "2048",
           "-b", "256", "-ub", "256", "-ngl", "999", "--fit", "off", "-fa", "on",
           "-ctk", "q8_0", "-ctv", "q8_0", "--cache-ram", str(ram),
           "--no-warmup", "-lv", "5"]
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


def sample(port, log, depth=None, *, switched=False, cold=True):
    start = len(log())
    body = BODY.copy()
    if depth is not None:
        body["recurrent_depth"] = depth
    data = request(port, CHAT, body)
    cached = data["usage"]["prompt_tokens_details"]["cached_tokens"]
    if cold:
        require(cached == 0, f"unexpected prefix reuse: {cached}")
    detail = data["__verbose"]
    tokens = detail["tokens"]
    probs = data["choices"][0]["logprobs"]["content"]
    require(len(tokens) == len(probs) == BODY["max_tokens"], "incomplete token trace")
    require(all(len(t["top_logprobs"]) == 3 for t in probs), "missing alternatives")
    if switched:
        expected = depth if depth is not None else 4
        actual = detail["generation_settings"]["recurrent_depth"]
        require(actual == expected, f"server reported {actual}, expected {expected}")
        graphs = re.findall(r"dory2 graph: loops=(\d+) tokens=(\d+)", log()[start:])
        require(graphs and all(int(k) == expected for k, n in graphs), f"unexpected graphs: {graphs}")
        if cold:
            require(any(int(n) > 1 for k, n in graphs) and any(int(n) == 1 for k, n in graphs),
                    "missing prefill or decode graph")
        print(f"requested={depth} graph={actual} cached={cached}", flush=True)
    return tokens, probs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("patched", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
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
            seen = set()
            for depth in (1, 4, 1, 2, 3, None):
                effective = depth or cap["default"]
                result = sample(port, log, depth, switched=True, cold=not ram or effective not in seen)
                seen.add(effective)
                expected = refs[effective]
                require(result[0] == expected[0], f"token mismatch at {depth}")
                require(result[1] == expected[1], f"logprob mismatch at {depth}")
            if ram:
                require("__TEST_TAG_PROMPT_CACHE_RESTORE__" in log(), "no RAM cache restore exercised")
            for bad in (0, -1, 5, 2**32 + 1, 1.5, "2", True, None):
                error = request(port, CHAT, dict(BODY, recurrent_depth=bad), 400)
                require("recurrent_depth" in str(error["error"]), "unrelated error")
            print("eight invalid inputs rejected", flush=True)
    print("All comparisons passed.")


if __name__ == "__main__":
    main()
