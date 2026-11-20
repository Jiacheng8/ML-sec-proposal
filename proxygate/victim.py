"""Victim LVLM captioner: Qwen2.5-VL-7B-Instruct, falling back to LLaVA-1.5-7B if it cannot be loaded."""
import torch
from PIL import Image


def to_pil(x):
    """[3,H,W] float in [0,1] -> PIL (uint8, the format a deployed pipeline would hand the VLM)."""
    return Image.fromarray((x.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())


class Victim:
    def __init__(self, cfg, device="cuda"):
        v = cfg["victim"]
        self.prompt, self.max_new_tokens, self.device = v["prompt"], v["max_new_tokens"], device
        if "llava" in v["primary"].lower():  # a LLaVA model chosen as the primary victim
            self._load_llava(v["primary"])
            self.name = v["primary"]
            return
        try:
            self._load_qwen(v["primary"])
            self.name = v["primary"]
        except (torch.cuda.OutOfMemoryError, RuntimeError, OSError) as e:
            print(f"[victim] could not load {v['primary']} ({e!r}); falling back to {v['fallback']}")
            torch.cuda.empty_cache()
            self._load_llava(v["fallback"])
            self.name = v["fallback"]

    def _load_qwen(self, model_id):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.kind = "qwen"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = "left"

    def _load_llava(self, model_id):
        from transformers import AutoProcessor, LlavaForConditionalGeneration
        self.kind = "llava"
        self.model = LlavaForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = "left"

    @torch.no_grad()
    def caption(self, images):
        """images: list of PIL images. Greedy decoding."""
        msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt}]}]
        text = self.processor.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=[text] * len(images), images=images, padding=True, return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        out = out[:, inputs["input_ids"].shape[1]:]
        return [s.strip() for s in self.processor.batch_decode(out, skip_special_tokens=True)]
