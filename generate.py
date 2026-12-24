"""request.json 을 읽어 이미지 1장을 만들고 images/ 에 저장한다 (CPU 전용)."""
import gc, json, re, time
from pathlib import Path
import torch
from diffusers import (AutoencoderKL, EulerDiscreteScheduler,
                       StableDiffusionXLPipeline, UNet2DConditionModel)
from diffusers.image_processor import VaeImageProcessor
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import pipeline

BASE = "stabilityai/stable-diffusion-xl-base-1.0"
req = json.loads(Path("request.json").read_text(encoding="utf-8"))
name = re.sub(r"[^\w-]", "-", req["name"])[:60]
w, h = (min(1344, max(512, int(req.get(k, 1024)) // 64 * 64)) for k in ("width", "height"))
seed = int(req.get("seed", 0))
t0 = time.time()
log = lambda m: print(f"[{time.time()-t0:.0f}s] {m}", flush=True)

# 메모리(16GB)를 넘지 않게 문장 해석 -> 그림 -> 복원 순서로 하나씩 올린다
pipe = StableDiffusionXLPipeline.from_pretrained(
    BASE, unet=None, vae=None, variant="fp16", torch_dtype=torch.float32)
with torch.no_grad():
    emb, _, pooled, _ = pipe.encode_prompt(
        req["prompt"], device="cpu", do_classifier_free_guidance=False)
del pipe; gc.collect(); log("prompt encoded")

cfg = UNet2DConditionModel.load_config(BASE, subfolder="unet")
with torch.device("meta"):
    unet = UNet2DConditionModel.from_config(cfg)
unet.load_state_dict(load_file(hf_hub_download(
    "ByteDance/SDXL-Lightning", "sdxl_lightning_4step_unet.safetensors")), assign=True)
unet = unet.to(torch.float32).eval(); gc.collect(); log("unet loaded")

sch = EulerDiscreteScheduler.from_pretrained(
    BASE, subfolder="scheduler", timestep_spacing="trailing")
sch.set_timesteps(4)
x = torch.randn((1, 4, h // 8, w // 8),
                generator=torch.Generator().manual_seed(seed)) * sch.init_noise_sigma
cond = {"text_embeds": pooled,
        "time_ids": torch.tensor([[h, w, 0, 0, h, w]], dtype=torch.float32)}
with torch.no_grad():
    for i, t in enumerate(sch.timesteps):
        eps = unet(sch.scale_model_input(x, t), t, encoder_hidden_states=emb,
                   added_cond_kwargs=cond).sample
        x = sch.step(eps, t, x).prev_sample
        log(f"step {i+1}/4")
del unet; gc.collect()

vae = AutoencoderKL.from_pretrained(BASE, subfolder="vae", torch_dtype=torch.float32)
vae.enable_tiling()
with torch.no_grad():
    img = vae.decode(x / vae.config.scaling_factor).sample
img = VaeImageProcessor().postprocess(img, output_type="pil")[0]; log("decoded")

# 공개 저장소에 올라가므로 선정적 이미지는 저장하지 않는다
check = pipeline("image-classification", model="Falconsai/nsfw_image_detection")
score = {r["label"]: r["score"] for r in check(img)}["nsfw"]
log(f"nsfw score {score:.3f}")
if score > 0.5:
    raise SystemExit("선정적 이미지로 판정되어 저장하지 않았습니다.")

Path("images").mkdir(exist_ok=True)
out = Path("images") / f"{name}-{seed}.png"
img.save(out); log(f"saved {out}")
