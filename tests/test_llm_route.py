import unittest
from unittest.mock import patch

from shared.config import llm_route, settings
from shared.llm import openrouter_extra_body


class LLMRouteTests(unittest.TestCase):
    def test_openrouter_route(self):
        with patch.object(settings, "OPENROUTER_API_KEY", "or-key"), \
             patch.object(settings, "OPENROUTER_API_BASE", "https://openrouter.test/api/v1"):
            route = llm_route("openrouter/qwen/qwen3.5-9b")
        self.assertEqual(route["api_key"], "or-key")
        self.assertEqual(route["api_base"], "https://openrouter.test/api/v1")

    def test_openrouter_requires_key(self):
        with patch.object(settings, "OPENROUTER_API_KEY", ""):
            with self.assertRaises(RuntimeError):
                llm_route("openrouter/qwen/qwen3.5-9b")

    def test_default_provider_route_unchanged(self):
        with patch.object(settings, "MARITACA_API_KEY", ""), \
             patch.object(settings, "MARITACA_API_BASE", ""):
            route = llm_route("gpt-6-luna")
        self.assertIsNone(route["api_key"])
        self.assertIsNone(route["api_base"])

    def test_maritaca_route_unchanged(self):
        with patch.object(settings, "MARITACA_API_KEY", "m-key"), \
             patch.object(settings, "MARITACA_API_BASE", "https://maritaca.test"):
            route = llm_route("gpt-6-luna")
        self.assertEqual(route["api_key"], "m-key")
        self.assertEqual(route["api_base"], "https://maritaca.test")


    def test_openrouter_provider_pin(self):
        with patch.object(settings, "OPENROUTER_PROVIDER_ONLY", "primeintellect/bf16"), \
             patch.object(settings, "OPENROUTER_ALLOW_FALLBACKS", False):
            body = openrouter_extra_body("none")
        self.assertEqual(body["reasoning"], {"effort": "none"})
        self.assertEqual(body["provider"], {
            "only": ["primeintellect/bf16"], "allow_fallbacks": False,
        })

    def test_openrouter_no_provider_pin(self):
        with patch.object(settings, "OPENROUTER_PROVIDER_ONLY", ""):
            body = openrouter_extra_body("none")
        self.assertNotIn("provider", body)


if __name__ == "__main__":
    unittest.main()


class GenerateCompletionRoutingTests(unittest.TestCase):
    def test_entity_extraction_does_not_inherit_answer_settings(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from shared.llm import generate_completion

        fake = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="A, B"))])
        with patch("shared.llm.completion", return_value=fake) as mocked, \
             patch.object(settings, "GENERATION_MODEL", "openrouter/qwen/qwen3.5-9b"), \
             patch.object(settings, "GENERATION_REASONING_EFFORT", "none"), \
             patch.object(settings, "GENERATION_TEMPERATURE", 0.0):
            answer = generate_completion(
                "extract entities",
                model="gpt-6-luna",
                inherit_generation_settings=False,
            )
        self.assertEqual(answer, "A, B")
        kwargs = mocked.call_args.kwargs
        self.assertEqual(kwargs["model"], "gpt-6-luna")
        self.assertNotIn("temperature", kwargs)
        self.assertNotIn("extra_body", kwargs)
