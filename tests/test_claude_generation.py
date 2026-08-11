import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from clinical_rag.cli import make_parser
from clinical_rag.generation import generate_prompt_with_claude


class _FakeMessages:
    def __init__(self, owner):
        self.owner = owner

    def create(self, **kwargs):
        self.owner.request = kwargs
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text='{"abstain":true,"reason":"No evidence","claims":[]}')]
        )


class _FakeAnthropicClient:
    latest = None

    def __init__(self, api_key):
        self.api_key = api_key
        self.request = None
        self.messages = _FakeMessages(self)
        _FakeAnthropicClient.latest = self


class ClaudeGenerationTests(unittest.TestCase):
    def test_cli_accepts_claude_provider_arguments(self):
        args = make_parser().parse_args(
            [
                "ask",
                "clinical question",
                "--generator",
                "claude",
                "--claude-model",
                "test-claude-model",
                "--claude-max-tokens",
                "900",
            ]
        )
        self.assertEqual(args.generator, "claude")
        self.assertEqual(args.claude_model, "test-claude-model")
        self.assertEqual(args.claude_max_tokens, 900)

    def test_external_generation_requires_explicit_authorization(self):
        with self.assertRaisesRegex(RuntimeError, "External generation is disabled"):
            generate_prompt_with_claude(
                "system",
                "user",
                [],
                "test-claude-model",
                100,
                False,
            )

    def test_anthropic_key_is_required(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "ANTHROPIC_API_KEY is not set"):
                generate_prompt_with_claude(
                    "system",
                    "user",
                    [],
                    "test-claude-model",
                    100,
                    True,
                )

    def test_messages_request_and_text_extraction(self):
        fake_module = types.ModuleType("anthropic")
        fake_module.Anthropic = _FakeAnthropicClient
        with patch.dict(sys.modules, {"anthropic": fake_module}):
            with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-only-key"}):
                draft = generate_prompt_with_claude(
                    "system instructions",
                    "user prompt",
                    [],
                    "test-claude-model",
                    512,
                    True,
                    "previous validation error",
                )

        client = _FakeAnthropicClient.latest
        self.assertEqual(client.api_key, "test-only-key")
        self.assertEqual(client.request["model"], "test-claude-model")
        self.assertEqual(client.request["max_tokens"], 512)
        self.assertEqual(client.request["system"], "system instructions")
        self.assertIn("previous validation error", client.request["messages"][0]["content"])
        self.assertIn('"abstain":true', draft.raw_text)


if __name__ == "__main__":
    unittest.main()
