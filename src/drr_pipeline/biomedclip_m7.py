"""Pinned local BiomedCLIP checkpoint and FP32 inference for M7."""
from __future__ import annotations

import fcntl
import json
import re
from pathlib import Path

from .m7 import sha256, write_json

MODEL = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
MODEL_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"
TEXT_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
TEXT_REVISION = "d673b8835373c6fa116d6d8006b33d48734e305d"
WEIGHTS = "open_clip_pytorch_model.bin"


def verify_lock(root):
    root = Path(root)
    lock = json.loads((root / "model_lock.json").read_text())
    if (lock["model_repo"], lock.get("model_revision"), lock.get("text_repo"), lock.get("text_revision")) != (
            MODEL, MODEL_REVISION, TEXT_MODEL, TEXT_REVISION):
        raise ValueError("Model lock không khớp repo/revision M7 đã chốt.")
    for field in ("model_revision", "text_revision"):
        if not re.fullmatch(r"[0-9a-f]{40}", lock[field]):
            raise ValueError(f"Model lock thiếu commit cố định: {field}")
    required = {f"model/{WEIGHTS}", "model/open_clip_config.json", "text/config.json", "text/vocab.txt"}
    if not required <= lock["files"].keys():
        raise ValueError("Model lock thiếu trọng số/config/tokenizer.")
    for name, digest in lock["files"].items():
        if Path(name).is_absolute() or ".." in Path(name).parts or sha256(root / name) != digest:
            raise ValueError(f"Checkpoint/config/tokenizer lệch hash: {name}")
    # Extra untracked weights could take precedence in OpenCLIP's checkpoint search.
    extra = [p.name for p in (root / "model").iterdir()
             if p.suffix in {".bin", ".pt", ".pth", ".safetensors"} and p.name != WEIGHTS]
    if extra:
        raise ValueError(f"Thư mục model có trọng số ngoài lock: {extra}")
    return lock


def prepare_model(root):
    """Resolve each repo once, download exact commits, then hash all required files."""
    from huggingface_hub import HfApi, hf_hub_download

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError("Một tiến trình khác đang chuẩn bị checkpoint.") from e
        if (root / "model_lock.json").exists():
            return verify_lock(root)
        plan_path = root / "download_plan.json"
        api = HfApi()
        if plan_path.exists():
            plan = json.loads(plan_path.read_text())
        else:
            plan = dict(model_repo=MODEL, model_revision=MODEL_REVISION)
            write_json(plan_path, plan)
        if (plan["model_repo"], plan["model_revision"]) != (MODEL, MODEL_REVISION):
            raise ValueError("Kế hoạch tải không khớp M7.")
        config_path = hf_hub_download(MODEL, "open_clip_config.json", revision=plan["model_revision"],
                                      local_dir=root / "model")
        config = json.loads(Path(config_path).read_text())
        tc = config["model_cfg"]["text_cfg"]
        text_repo = tc["hf_model_name"]
        if text_repo != TEXT_MODEL or tc.get("hf_tokenizer_name", text_repo) != text_repo:
            raise ValueError("Tokenizer repo khác text encoder; cần kiểm cấu hình trước khi chạy.")
        if "text_revision" not in plan:
            info = api.model_info(text_repo, revision=TEXT_REVISION)
            plan.update(text_repo=text_repo, text_revision=info.sha,
                        text_files=[s.rfilename for s in info.siblings if s.rfilename in {
                            "config.json", "tokenizer.json", "tokenizer_config.json",
                            "special_tokens_map.json", "vocab.txt", "added_tokens.json"}])
            write_json(plan_path, plan)
        if plan["text_repo"] != text_repo or plan["text_revision"] != TEXT_REVISION:
            raise ValueError("Text repo trong kế hoạch tải không khớp config.")
        names = ["model/open_clip_config.json", f"model/{WEIGHTS}"]
        print("Tải checkpoint revision", plan["model_revision"], flush=True)
        hf_hub_download(MODEL, WEIGHTS, revision=plan["model_revision"], local_dir=root / "model")
        for name in plan["text_files"]:
            hf_hub_download(text_repo, name, revision=plan["text_revision"], local_dir=root / "text")
            names.append(f"text/{name}")
        lock = {**plan, "files": {name: sha256(root / name) for name in names}}
        write_json(root / "model_lock.json", lock)
        return verify_lock(root)


class Encoder:
    """Only local files are loaded; both towers and forward passes remain FP32."""

    def __init__(self, root, device):
        import torch
        import open_clip
        from open_clip.tokenizer import HFTokenizer

        root = Path(root).resolve()
        self.lock = verify_lock(root)
        cfg = json.loads((root / "model/open_clip_config.json").read_text())
        tc = dict(cfg["model_cfg"]["text_cfg"])
        tc.update(hf_model_name=str(root / "text"), hf_tokenizer_name=str(root / "text"),
                  hf_model_pretrained=False)
        self.model, self.preprocess = open_clip.create_model_from_pretrained(
            f"local-dir:{root / 'model'}", precision="fp32", device=device,
            pretrained_text=False, text_cfg=tc)
        self.model.float().eval().requires_grad_(False)
        if any(p.dtype != torch.float32 for p in self.model.parameters() if p.is_floating_point()):
            raise ValueError("Model không hoàn toàn FP32.")
        self.tokenizer = HFTokenizer(str(root / "text"), context_length=256,
                                     local_files_only=True, **tc.get("tokenizer_kwargs", {}))
        self.device = torch.device(device)
        self.preprocess_config = getattr(self.model.visual, "preprocess_cfg", {})

    def encode_text(self, texts):
        import torch
        tokens = self.tokenizer(list(texts), context_length=256).to(self.device)
        if tokens.shape[1] != 256:
            raise ValueError("Sai text context length.")
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=False):
            result = self.model.encode_text(tokens)
        if result.dtype != torch.float32:
            raise ValueError("Text embedding không FP32.")
        return result.cpu().numpy()

    def encode_image(self, image):
        import torch
        x = self.preprocess(image).unsqueeze(0).to(self.device, dtype=torch.float32)
        if tuple(x.shape) != (1, 3, 224, 224):
            raise ValueError(f"Sai kích thước đầu vào: {tuple(x.shape)}")
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=False):
            result = self.model.encode_image(x)
        if result.dtype != torch.float32:
            raise ValueError("Image embedding không FP32.")
        return result.cpu().numpy()
