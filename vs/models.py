"""Model loading + the two feature extractors (VLM hidden states, SD target)."""
import torch
from . import config as C


def load_vlm():
    """Load Qwen3-VL, frozen, for text-only hidden-state extraction.

    Text-only -> load the tokenizer directly and skip the multimodal
    processor (which pulls in a torchvision-dependent video processor).
    """
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.VLM_PATH)
    model = AutoModelForImageTextToText.from_pretrained(
        C.VLM_PATH, torch_dtype=C.DTYPE, device_map=C.DEVICE
    )
    model.eval().requires_grad_(False)
    return model, tok


def load_sd():
    """Load sd-turbo pipeline, frozen."""
    from diffusers import AutoPipelineForText2Image
    pipe = AutoPipelineForText2Image.from_pretrained(
        C.SD_PATH, torch_dtype=C.DTYPE
    ).to(C.DEVICE)
    pipe.set_progress_bar_config(disable=True)
    return pipe


@torch.no_grad()
def vlm_hidden(model, tok, prompts):
    """Text -> (hidden[B,S,2048], mask[B,S]) tapped at C.VLM_LAYER.

    Raw prompt tokens (no chat template) for clean conditioning.
    """
    enc = tok(
        list(prompts), return_tensors="pt", padding="max_length",
        truncation=True, max_length=C.VLM_MAX_TOKENS,
    ).to(C.DEVICE)
    out = model(
        input_ids=enc.input_ids, attention_mask=enc.attention_mask,
        output_hidden_states=True,
    )
    h = out.hidden_states[C.VLM_LAYER]          # [B,S,2048]
    return h.float(), enc.attention_mask.float()


def is_sdxl(pipe):
    """SDXL-family pipelines carry a second text encoder + a pooled embedding."""
    return getattr(pipe, "text_encoder_2", None) is not None


@torch.no_grad()
def sd_target(pipe, prompts):
    """Ground-truth conditioning the UNet expects.

    Returns (seq, pool):
      - single-encoder (sd-turbo): seq[B,77,1024], pool=None
      - SDXL:                      seq[B,77,2048], pool[B,1280]
    """
    if is_sdxl(pipe):
        seq, _, pool, _ = pipe.encode_prompt(
            prompt=list(prompts), prompt_2=None, device=C.DEVICE,
            num_images_per_prompt=1, do_classifier_free_guidance=False,
        )
        return seq.float(), pool.float()
    seq, _ = pipe.encode_prompt(
        list(prompts), device=C.DEVICE, num_images_per_prompt=1,
        do_classifier_free_guidance=False,
    )
    return seq.float(), None
