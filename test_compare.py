"""Exercise the real comparison loop without loading a model."""
from contextlib import contextmanager, redirect_stdout
import io
import sys
import unittest
from unittest.mock import patch

import compare


class CacheRegression(unittest.TestCase):
    def replay(self, hits, markers):
        trace = []
        calls = []

        @contextmanager
        def server(exe, model, fixed=None, ram=0):
            yield (fixed, ram), lambda: "".join(trace)

        def request(port, path, body=None, status=200):
            fixed, ram = port
            if path == "/props":
                return {"recurrent_depth": {"default": 4, "max": 4}}
            if status == 400:
                return {"error": "recurrent_depth"}
            depth = fixed or body.get("recurrent_depth", 4)
            cached = 0
            if ram:
                i = len(calls)
                calls.append(depth)
                cached = hits[i]
                if i in markers:
                    trace.append("__TEST_TAG_PROMPT_CACHE_RESTORE__\n")
            trace.extend(f"dory2 graph: loops={depth} tokens={n}\n" for n in (8, 1))
            length = body["max_tokens"]
            return {
                "usage": {"prompt_tokens_details": {"cached_tokens": cached}},
                "__verbose": {"tokens": [depth] * length,
                              "generation_settings": {"recurrent_depth": depth}},
                "choices": [{"logprobs": {"content": [{"top_logprobs": [1, 2, 3]}] * length}}],
            }

        with patch.object(compare, "server", server), patch.object(compare, "request", request), \
                patch.object(sys, "argv", ["compare.py", "ref", "patched", __file__]), \
                redirect_stdout(io.StringIO()):
            compare.main()
        self.assertEqual(calls, [1, 4, 1, 2, 3, 4])

    def test_later_hit_cannot_cover_missed_return(self):
        with self.assertRaisesRegex(RuntimeError, "cached_tokens"):
            self.replay([0, 0, 0, 0, 0, 27], {5})

    def test_marker_from_another_request_is_insufficient(self):
        with self.assertRaisesRegex(RuntimeError, "restore marker"):
            self.replay([0, 0, 8, 0, 0, 0], {1})

    def test_marker_without_reuse_is_insufficient(self):
        with self.assertRaisesRegex(RuntimeError, "cached_tokens"):
            self.replay([0] * 6, {2})

    def test_first_visit_must_be_cold(self):
        with self.assertRaisesRegex(RuntimeError, "unexpected prefix reuse"):
            self.replay([0, 8, 8, 0, 0, 0], {1, 2})

    def test_positive_hit_of_any_length(self):
        self.replay([0, 0, 8, 0, 0, 0], {2})
