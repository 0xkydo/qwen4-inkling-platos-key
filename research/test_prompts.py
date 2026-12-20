"""Check prompt text and subject offsets with PyTorch and no model downloads."""
import unittest

if __package__:
    from .src.plato.lm import LM
else:
    from src.plato.lm import LM


class Tokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        turn, = messages
        text = f"<{turn['role']}>{turn['content']}"
        return text + "<assistant>" if add_generation_prompt else text


class PromptTests(unittest.TestCase):
    def test_render(self):
        lm = object.__new__(LM)
        lm.tok = Tokenizer()
        lm.family = "unknown"
        lm._start = "<bos>"
        fact = {"prompt": "The capital of France is", "subj_span": [15, 21]}
        for mode, expected in [
            ("base", "<bos>The capital of France is"),
            ("chat_user", "<user>The capital of France is<assistant>"),
            ("chat", "<user>The capital of France is<assistant>"),
            ("chat_prefill", "<user>Continue the sentence.<assistant>The capital of France is"),
        ]:
            with self.subTest(mode=mode):
                lm.prompt_mode = mode
                text, start, end = lm.render(fact)
                self.assertEqual(text, expected)
                self.assertEqual(text[start:end], "France")


if __name__ == "__main__":
    unittest.main()
