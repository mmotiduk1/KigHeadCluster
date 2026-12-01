from contextlib import nullcontext

import numpy as np
from PIL import Image, ImageOps

from .photos import dedup


class Inference:
    def __init__(self, feature_path, detector_path, preference, memory):
        import torch
        from transformers import AutoConfig, AutoImageProcessor, AutoModel
        self.torch = torch
        if preference == "CUDA" and not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，请检查环境或选择 CPU")
        self.device = "cuda" if preference != "CPU" and torch.cuda.is_available() else "cpu"
        self.memory = memory
        self.batch = 16 if self.device == "cuda" else 4
        config = AutoConfig.from_pretrained(feature_path, local_files_only=True)
        if config.model_type not in ("dinov2", "dinov2_with_registers"):
            raise ValueError("请选择 DINOv2 特征模型目录")
        self.processor = AutoImageProcessor.from_pretrained(feature_path, local_files_only=True, use_fast=False)
        self.encoder = AutoModel.from_pretrained(feature_path, local_files_only=True,
                                                 use_safetensors=True).eval().to(self.device)
        self.detector_path = detector_path
        self.detector = None

    def precision(self):
        if self.device == "cuda":
            return self.torch.autocast("cuda", dtype=self.torch.float16)
        return nullcontext()

    def detect(self, image, prompt, threshold):
        if self.detector is None:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            self.detector_processor = AutoProcessor.from_pretrained(
                self.detector_path, local_files_only=True)
            self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.detector_path, local_files_only=True, use_safetensors=True).eval().to(self.device)
        args = self.detector_processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        with self.torch.inference_mode(), self.precision():
            outputs = self.detector(**args)
        result = self.detector_processor.post_process_grounded_object_detection(
            outputs, args.input_ids, box_threshold=threshold, text_threshold=.20,
            target_sizes=[image.size[::-1]])[0]
        return dedup(zip(result["boxes"].tolist(), result["scores"].tolist()), image.size)

    def encode_block(self, images):
        # Square padding keeps the full selected crop visible after preprocessing.
        inputs = self.processor(images=[ImageOps.pad(im, (224, 224),
                                                      Image.Resampling.BICUBIC, (124, 116, 104))
                                        for im in images], return_tensors="pt").to(self.device)
        with self.torch.inference_mode(), self.precision():
            output = self.encoder(**inputs).last_hidden_state.float()
            cls = self.torch.nn.functional.normalize(output[:, 0], dim=1)
            patches = self.torch.nn.functional.normalize(output[:, 1:].mean(1), dim=1)
            vector = self.torch.cat((cls, patches), dim=1).cpu().numpy().astype("<f4")
        if self.device == "cuda":
            free, total = self.torch.cuda.mem_get_info()
            self.memory(f"显存 {(total-free)/2**30:.1f} / {total/2**30:.1f} GiB，批大小 {self.batch}")
        if not np.isfinite(vector).all():
            raise ValueError("特征包含非有限值")
        return vector

    def encode(self, images):
        index = 0
        while index < len(images):
            end = index + self.batch
            try:
                vectors = self.encode_block(images[index:end])
            except self.torch.OutOfMemoryError:
                if self.batch == 1 or self.device != "cuda":
                    raise
            else:
                yield from vectors
                index = end
                continue
            self.batch = max(1, self.batch // 2)
            self.torch.cuda.empty_cache()

