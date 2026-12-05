"""Truncation middleware invariants. Regression guards for #361 and e802b32.

Truncated structuredContent must still validate against the tool's
outputSchema, and truncation metadata must live under `_meta`, not
merged into structuredContent.
"""

import importlib
import json
import os
import sys
import pathlib
import unittest
from typing import TypedDict
from unittest import mock

from jsonschema import Draft202012Validator

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _mcp_spec_support import (
    CALL_TOOL_RESULT_SCHEMA,
    McpHttpTestServer,
    McpServer,
    assert_schema,
    call_rpc,
    load_ida_rpc_module,
)


class _Item(TypedDict):
    name: str
    value: int


class _ListResult(TypedDict):
    items: list[_Item]
    count: int


def _fresh_truncated_server() -> McpServer:
    """McpServer with the production truncation middleware (rpc.py) applied."""
    rpc = load_ida_rpc_module()
    srv = rpc.McpServer("truncation-test")
    original = srv.registry.methods["tools/call"]

    def patched(name, arguments=None, _meta=None):
        response = original(name, arguments, _meta)
        return rpc._limit_output_response(response)

    srv.registry.methods["tools/call"] = patched
    return srv


class TruncationInvariantTests(unittest.TestCase):
    def _call_large_list_tool(self, srv):
        @srv.tool
        def big_list() -> _ListResult:
            """Returns a huge list; forces truncation."""
            return {
                "items": [{"name": f"n{i}", "value": i} for i in range(5000)],
                "count": 5000,
            }

        tools = call_rpc(srv, "tools/list")["tools"]
        tool = next(t for t in tools if t["name"] == "big_list")
        result = call_rpc(srv, "tools/call", name="big_list", arguments={})
        return tool, result

    def test_truncation_actually_triggers_on_large_output(self):
        srv = _fresh_truncated_server()
        _, result = self._call_large_list_tool(srv)
        self.assertIn("_meta", result)
        self.assertIn("ida_mcp", result["_meta"])

    def test_truncated_structuredContent_matches_outputSchema(self):
        srv = _fresh_truncated_server()
        tool, result = self._call_large_list_tool(srv)
        Draft202012Validator(tool["outputSchema"]).validate(result["structuredContent"])

    def test_truncated_response_envelope_is_valid_call_tool_result(self):
        srv = _fresh_truncated_server()
        _, result = self._call_large_list_tool(srv)
        assert_schema(result, CALL_TOOL_RESULT_SCHEMA)

    def test_truncation_metadata_not_inside_structuredContent(self):
        # Regression for #361: underscore-prefixed fields must not leak.
        srv = _fresh_truncated_server()
        _, result = self._call_large_list_tool(srv)
        leaked = [k for k in result["structuredContent"] if k.startswith("_")]
        self.assertFalse(leaked, f"leaked keys: {leaked}")

    def test_truncated_items_do_not_contain_sentinel_dict(self):
        # Regression for e802b32: no {"_truncated": ...} appended to lists.
        srv = _fresh_truncated_server()
        _, result = self._call_large_list_tool(srv)
        for item in result["structuredContent"].get("items", []):
            with self.subTest(item=item):
                self.assertEqual(set(item.keys()), {"name", "value"})

    def test_download_url_is_valid_looking_url(self):
        srv = _fresh_truncated_server()
        _, result = self._call_large_list_tool(srv)
        meta = result["_meta"]["ida_mcp"]
        self.assertTrue(meta["output_truncated"])
        self.assertTrue(meta["download_url"].startswith("http://"))
        self.assertIn("/output/", meta["download_url"])

    def test_content_text_blocks_are_valid(self):
        srv = _fresh_truncated_server()
        _, result = self._call_large_list_tool(srv)
        self.assertGreaterEqual(len(result["content"]), 1)
        for block in result["content"]:
            with self.subTest(block=block):
                self.assertEqual(block["type"], "text")
                self.assertIsInstance(block["text"], str)

    def test_preview_respects_aggregate_character_budget(self):
        class ManyStrings(TypedDict):
            fields: dict[str, str]

        srv = _fresh_truncated_server()

        @srv.tool
        def many_strings() -> ManyStrings:
            """Returns many independently large string fields."""
            return {"fields": {f"field_{i}": "x" * 10000 for i in range(20)}}

        result = call_rpc(srv, "tools/call", name="many_strings", arguments={})
        preview = result["structuredContent"]
        rpc = load_ida_rpc_module()
        self.assertLessEqual(
            len(json.dumps(preview)), rpc.OUTPUT_LIMIT_PREVIEW_MAX_CHARS
        )


class CachedOutputReadTests(unittest.TestCase):
    def setUp(self):
        self.rpc = load_ida_rpc_module()
        self.enterContext(mock.patch.object(self.rpc, "_output_cache", {}))
        self.srv = _fresh_truncated_server()
        self.data = {"code": "\\" * 26_000 + '\n"\u0000\U0001f680'}
        self.calls = 0

        @self.srv.tool
        def large_output() -> dict:
            self.calls += 1
            return self.data

        self.assertIn("output_read", self.rpc.MCP_SERVER.tools.methods)
        self.srv.tool(self.rpc.MCP_SERVER.tools.methods["output_read"])

    def _cache_large_output(self):
        result = call_rpc(self.srv, "tools/call", name="large_output")
        return result["_meta"]["ida_mcp"]

    def _read_page(self, output_id, **arguments):
        return call_rpc(
            self.srv,
            "tools/call",
            name="output_read",
            arguments={"output_id": output_id, **arguments},
        )

    def test_escaped_pages_reassemble_the_cached_snapshot(self):
        expected = json.dumps(self.data)
        meta = self._cache_large_output()
        self.data["code"] = "changed after caching"
        self.assertEqual(meta["total_chars"], len(expected))
        self.assertTrue(meta["output_read_available"])

        offset = 0
        parts = []
        with McpHttpTestServer(self.srv) as harness:
            while offset < len(expected):
                status, headers, response = harness.post_jsonrpc(
                    "tools/call",
                    {
                        "name": "output_read",
                        "arguments": {
                            "output_id": meta["output_id"],
                            "offset": offset,
                            "count": 100_000,
                        },
                    },
                )
                self.assertEqual(status, 200)
                self.assertLess(int(headers["Content-Length"]), 50_000)
                result = response["result"]
                self.assertFalse(result["isError"])
                page = result["structuredContent"]
                self.assertEqual(page["output_id"], meta["output_id"])
                self.assertEqual(page["offset"], offset)
                self.assertEqual(page["total_chars"], len(expected))
                self.assertEqual(len(page["text"]), min(4000, len(expected) - offset))
                self.assertEqual(page["next_offset"], offset + len(page["text"]))
                parts.append(page["text"])
                offset = page["next_offset"]
                self.assertEqual(page["done"], offset == len(expected))

        self.assertEqual("".join(parts), expected)
        self.assertEqual(self.rpc.get_cached_output(meta["output_id"]), json.loads(expected))
        self.assertEqual(self.calls, 1)

    def test_output_read_validates_offsets_and_counts(self):
        meta = self._cache_large_output()
        output_id = meta["output_id"]
        total = meta["total_chars"]
        for arguments, field in [
            ({"offset": -1}, "offset"),
            ({"offset": total + 1}, "offset"),
            ({"offset": True}, "offset"),
            ({"count": 0}, "count"),
        ]:
            with self.subTest(arguments=arguments):
                result = self._read_page(output_id, **arguments)
                self.assertTrue(result["isError"])
                self.assertIn(field, result["content"][0]["text"])

        page = self._read_page(output_id, offset=total)["structuredContent"]
        self.assertEqual(page["text"], "")
        self.assertEqual(page["next_offset"], total)
        self.assertTrue(page["done"])

    def test_output_read_reports_evicted_and_unknown_ids(self):
        with mock.patch.object(self.rpc, "OUTPUT_CACHE_MAX_SIZE", 1):
            evicted = self._cache_large_output()
            current = self._cache_large_output()

        for output_id in (evicted["output_id"], "unknown"):
            with self.subTest(output_id=output_id):
                result = self._read_page(output_id)
                self.assertTrue(result["isError"])
                self.assertIn("not found or expired", result["content"][0]["text"])
        current_page = self._read_page(current["output_id"])["structuredContent"]
        self.assertEqual(len(current_page["text"]), 4000)


class DownloadUrlDerivationOverHttpTests(unittest.TestCase):
    def test_download_url_uses_forwarded_public_base(self):
        srv = _fresh_truncated_server()

        @srv.tool
        def big_list() -> _ListResult:
            """Returns a huge list; forces truncation."""
            return {
                "items": [{"name": f"n{i}", "value": i} for i in range(5000)],
                "count": 5000,
            }

        with McpHttpTestServer(srv) as harness:
            status, _, response = harness.post_jsonrpc(
                "tools/call",
                {"name": "big_list", "arguments": {}},
                extra_headers={
                    "Forwarded": 'for=127.0.0.1;proto=https;host="mcp.example.com"',
                },
            )

        self.assertEqual(status, 200)
        meta = response["result"]["_meta"]["ida_mcp"]
        self.assertTrue(meta["download_url"].startswith("https://mcp.example.com/output/"))

    def test_download_url_uses_forwarded_prefix(self):
        srv = _fresh_truncated_server()

        @srv.tool
        def big_list() -> _ListResult:
            """Returns a huge list; forces truncation."""
            return {
                "items": [{"name": f"n{i}", "value": i} for i in range(5000)],
                "count": 5000,
            }

        with McpHttpTestServer(srv) as harness:
            status, _, response = harness.post_jsonrpc(
                "tools/call",
                {"name": "big_list", "arguments": {}},
                extra_headers={
                    "X-Forwarded-Proto": "https",
                    "X-Forwarded-Host": "mcp.example.com",
                    "X-Forwarded-Prefix": "/ida/proxy/",
                },
            )

        self.assertEqual(status, 200)
        meta = response["result"]["_meta"]["ida_mcp"]
        self.assertTrue(
            meta["download_url"].startswith(
                "https://mcp.example.com/ida/proxy/output/"
            )
        )


class NonTruncatedOutputsUnchangedTests(unittest.TestCase):
    def test_small_output_has_no_truncation_metadata(self):
        srv = _fresh_truncated_server()

        @srv.tool
        def small() -> _ListResult:
            """small list."""
            return {"items": [{"name": "n", "value": 1}], "count": 1}

        result = call_rpc(srv, "tools/call", name="small", arguments={})
        self.assertNotIn("ida_mcp", result.get("_meta") or {})

    def test_small_output_structuredContent_is_exact(self):
        srv = _fresh_truncated_server()

        @srv.tool
        def small() -> _ListResult:
            """small list."""
            return {"items": [{"name": "n", "value": 1}], "count": 1}

        result = call_rpc(srv, "tools/call", name="small", arguments={})
        self.assertEqual(
            result["structuredContent"],
            {"items": [{"name": "n", "value": 1}], "count": 1},
        )


class TruncationOverDeeplyNestedDataTests(unittest.TestCase):
    def test_nested_dict_output_still_schema_valid(self):
        class Deep(TypedDict):
            label: str
            value: str

        class Outer(TypedDict):
            levels: dict[str, Deep]

        srv = _fresh_truncated_server()

        @srv.tool
        def deep() -> Outer:
            """deep nested."""
            return {
                "levels": {f"k{i}": {"label": f"l{i}", "value": "v" * 200} for i in range(200)}
            }

        tools = call_rpc(srv, "tools/list")["tools"]
        tool = next(t for t in tools if t["name"] == "deep")
        result = call_rpc(srv, "tools/call", name="deep", arguments={})
        Draft202012Validator(tool["outputSchema"]).validate(result["structuredContent"])


class DownloadBaseUrlFromEnvTests(unittest.TestCase):
    """`IDA_MCP_URL` is the operator's public base URL for downloads (#383)."""

    @staticmethod
    def _reload_rpc_with_url(value: str | None):
        """Re-evaluate rpc.py with IDA_MCP_URL set to `value` (None: unset)."""
        rpc = load_ida_rpc_module()
        with mock.patch.dict(os.environ, clear=True):
            if value is not None:
                os.environ["IDA_MCP_URL"] = value
            importlib.reload(rpc)
        return rpc

    def tearDown(self):
        importlib.reload(load_ida_rpc_module())

    def test_blank_url_falls_back_to_the_default_base(self):
        for value in ["", "   ", None]:
            with self.subTest(IDA_MCP_URL=value):
                rpc = self._reload_rpc_with_url(value)
                self.assertEqual(
                    rpc.get_download_base_url(),
                    "http://127.0.0.1:13337",
                )

    def test_configured_url_is_used_verbatim_once_stripped(self):
        rpc = self._reload_rpc_with_url("  https://mcp.example.com/ida ")
        self.assertEqual(
            rpc.get_download_base_url(),
            "https://mcp.example.com/ida",
        )

    def test_truncated_output_still_advertises_an_absolute_download_url(self):
        self._reload_rpc_with_url("")
        srv = _fresh_truncated_server()

        @srv.tool
        def big_list() -> _ListResult:
            """Returns a huge list; forces truncation."""
            return {
                "items": [{"name": f"n{i}", "value": i} for i in range(5000)],
                "count": 5000,
            }

        result = call_rpc(srv, "tools/call", name="big_list", arguments={})
        meta = result["_meta"]["ida_mcp"]
        self.assertTrue(meta["output_truncated"])
        self.assertTrue(
            meta["download_url"].startswith("http://127.0.0.1:13337/output/"),
            meta["download_url"],
        )
        self.assertIn(meta["download_url"], meta["download_hint"])


if __name__ == "__main__":
    unittest.main()
