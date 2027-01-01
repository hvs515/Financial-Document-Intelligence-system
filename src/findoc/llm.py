"""LLM backends: local Transformers (with an optional LoRA adapter) or any OpenAI-compatible server."""

from __future__ import annotations

from typing import Protocol

import httpx

from .config import Settings


class LLM(Protocol):
    def generate(self, messages: list[dict], max_new_tokens: int = 400) -> str: ...


class TransformersLLM:
    def __init__(self, model: str, adapter: str = "", load_in_4bit: bool = False) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(adapter or model)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        kwargs: dict = {}
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto"
            # A T4 only emulates bf16. Its native fp16 answered 2.6 times faster in a test.
            native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            kwargs["dtype"] = torch.bfloat16 if native_bf16 else torch.float16
            if load_in_4bit:
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=kwargs["dtype"],
                )
        elif load_in_4bit:
            raise RuntimeError("4-bit loading needs a CUDA GPU, and none was found.")
        self._model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        if adapter:
            from peft import PeftModel

            self._model = PeftModel.from_pretrained(self._model, adapter)
        self._model.eval()

    def generate(self, messages: list[dict], max_new_tokens: int = 400) -> str:
        return self.generate_batch([messages], max_new_tokens)[0]

    def _prompt(self, messages: list[dict]) -> str:
        return self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def count_tokens(self, messages: list[dict]) -> int:
        return len(self._tokenizer(self._prompt(messages))["input_ids"])

    def generate_batch(self, batch: list[list[dict]], max_new_tokens: int = 400) -> list[str]:
        prompts = [self._prompt(messages) for messages in batch]
        # Pad on the left, so that every answer starts right after its prompt.
        inputs = self._tokenizer(
            prompts, return_tensors="pt", padding=len(prompts) > 1, padding_side="left"
        ).to(self._model.device)
        with self._torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # the same question over the same filing gives the same answer
                pad_token_id=self._tokenizer.pad_token_id,
            )
        new_tokens = output[:, inputs["input_ids"].shape[1]:]
        return [text.strip() for text in self._tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]


class OpenAICompatibleLLM:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "not-needed",
        client: httpx.Client | None = None,
    ) -> None:
        self._model = model
        self._client = client or httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=600,
        )

    def generate(self, messages: list[dict], max_new_tokens: int = 400) -> str:
        response = self._client.post(
            "/chat/completions",
            json={
                "model": self._model,
                "messages": messages,
                "max_tokens": max_new_tokens,
                "temperature": 0,
            },
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()


def build_llm(settings: Settings) -> LLM:
    if settings.llm_backend == "transformers":
        return TransformersLLM(settings.llm_model, settings.llm_adapter, settings.llm_load_in_4bit)
    if settings.llm_backend == "openai":
        return OpenAICompatibleLLM(settings.llm_base_url, settings.llm_model, settings.llm_api_key)
    raise ValueError(f"Unknown LLM backend: {settings.llm_backend}")


def generate_all(llm: LLM, prompts: list[list[dict]], max_new_tokens: int, batch_size: int = 8) -> list[str]:
    """Answer many prompts, in batches when the backend can. Evaluation runs need this to be fast.

    The longest prompts go first, batch_size at a time, so a size that doesn't fit in memory fails at
    once. Shorter ones follow in bigger batches that need no more room than the first.
    """
    if not hasattr(llm, "generate_batch"):
        return [llm.generate(messages, max_new_tokens) for messages in prompts]
    sizes = [llm.count_tokens(messages) + max_new_tokens for messages in prompts]
    order = sorted(range(len(prompts)), key=lambda row: -sizes[row])
    answers = [""] * len(prompts)
    done = 0
    while done < len(order):
        rows = order[done : done + batch_size * sizes[order[0]] // sizes[order[done]]]
        texts = llm.generate_batch([prompts[row] for row in rows], max_new_tokens)
        for row, text in zip(rows, texts):
            answers[row] = text
        done += len(rows)
        print(f"answered {done}/{len(prompts)}", flush=True)
    return answers
