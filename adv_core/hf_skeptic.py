"""Hugging Face + PEFT 4-bit QLoRA Skeptic client compatible with LLMClient."""

import asyncio
from contextlib import nullcontext
import os
from pathlib import Path
from typing import Any, Dict, Optional

from adv_core.agents import LLMResponse

TRAINED_SKEPTIC_SYSTEM_PROMPT = (
    "You are an adversarial code skeptic. Given a problem and candidate Python solution, "
    "output ONLY a minimal executable Python assert statement that falsifies the code."
)

_ORCHESTRATOR_PROMPT_SUFFIX = "\n\nWrite executable Python assertions to break this candidate."


def _resolve_hf_token(explicit: Optional[str] = None) -> Optional[str]:
    """Return a clean non-empty Hugging Face token or None (never an empty string)."""
    raw = explicit if explicit is not None else os.getenv("HF_TOKEN", "")
    cleaned = (raw or "").strip()
    return cleaned or None


def _model_dtype_kwarg(compute_dtype: Any) -> Dict[str, Any]:
    """Use dtype= on transformers>=4.56 to avoid torch_dtype deprecation notice on Colab."""
    try:
        import transformers

        parts = [int(x) for x in transformers.__version__.split(".")[:2] if x.isdigit()]
        if tuple(parts) >= (4, 56):
            return {"dtype": compute_dtype}
    except Exception:
        pass
    return {"torch_dtype": compute_dtype}


class HuggingFaceSkepticClient:
    """Async LLMClient wrapper around the 4-bit QLoRA fine-tuned Qwen2.5-Coder-7B Skeptic."""

    def __init__(
        self,
        adapter_path: str = "training/outputs/checkpoints/skeptic_qlora",
        base_model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        use_trained_system_prompt: bool = True,
        hf_token: Optional[str] = None,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
    ) -> None:
        self.adapter_path = str(adapter_path)
        self.base_model_id = base_model_id
        self.use_trained_system_prompt = use_trained_system_prompt
        self.hf_token = _resolve_hf_token(hf_token)
        self._model = model
        self._tokenizer = tokenizer
        self.model_name = f"qlora:{self.adapter_path}"

    def _normalize_prompts(self, system_prompt: str, user_prompt: str) -> tuple[str, str]:
        """Align orchestrator prompts with the SFT distribution when enabled."""
        if not self.use_trained_system_prompt:
            return system_prompt, user_prompt
        cleaned_user = user_prompt
        if cleaned_user.endswith(_ORCHESTRATOR_PROMPT_SUFFIX):
            cleaned_user = cleaned_user[: -len(_ORCHESTRATOR_PROMPT_SUFFIX)]
        return TRAINED_SKEPTIC_SYSTEM_PROMPT, cleaned_user

    def load(self) -> None:
        """Lazy-load 4-bit NF4 base model and PEFT adapter on GPU (Colab)."""
        if self._model is not None and self._tokenizer is not None:
            return

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError(
                "HuggingFaceSkepticClient.load() requires a CUDA GPU (run on Google Colab T4/L4/A100)."
            )

        torch.cuda.empty_cache()
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        token = _resolve_hf_token(self.hf_token)

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )

        tok_src = (
            self.adapter_path
            if (Path(self.adapter_path) / "tokenizer_config.json").exists()
            else self.base_model_id
        )
        self._tokenizer = AutoTokenizer.from_pretrained(tok_src, token=token)
        self._tokenizer.padding_side = "left"
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_id,
            quantization_config=bnb_config,
            device_map={"": 0},
            token=token,
            **_model_dtype_kwarg(compute_dtype),
        )
        self._model = PeftModel.from_pretrained(
            base_model,
            self.adapter_path,
            token=token,
        )
        self._model.eval()

    def _generate_sync(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        self.load()
        assert self._model is not None and self._tokenizer is not None

        sys_p, usr_p = self._normalize_prompts(system_prompt, user_prompt)
        messages = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": usr_p},
        ]

        if hasattr(self._tokenizer, "apply_chat_template"):
            prompt_text = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt_text = f"{sys_p}\n\n{usr_p}\n"

        inputs = self._tokenizer(prompt_text, return_tensors="pt")
        device = getattr(self._model, "device", None)
        if device is not None and hasattr(inputs, "to"):
            inputs = inputs.to(device)

        input_ids = inputs["input_ids"]
        prompt_tokens = int(input_ids.shape[-1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": getattr(self._tokenizer, "pad_token_id", None),
            "eos_token_id": getattr(self._tokenizer, "eos_token_id", None),
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        try:
            import torch

            no_grad_ctx = torch.no_grad()
        except ImportError:
            no_grad_ctx = nullcontext()

        with no_grad_ctx:
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0][prompt_tokens:]
        completion_tokens = int(len(new_tokens))
        content = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        return LLMResponse(
            content=content,
            model=self.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> LLMResponse:
        """Asynchronously generate a falsifying assertion using the QLoRA Skeptic."""
        return await asyncio.to_thread(
            self._generate_sync,
            system_prompt,
            user_prompt,
            temperature,
            max_tokens,
        )
