"""PixelDojo media nodes. Keys stay outside serialized ComfyUI workflows."""

import os
import tempfile
import uuid
from io import BytesIO
from pathlib import Path
from typing import ClassVar

import folder_paths
import numpy as np
import torch
from PIL import Image

from .pixeldojo_client import PixelDojo

PROMPT = ("STRING", {"multiline": True, "default": ""})
RATIO = (["16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3"],)
SECONDS = ("INT", {"default": 5, "min": 1, "max": 20})


def client():
    key = os.getenv("PIXELDOJO_API_KEY", "").strip()
    key_file = Path(__file__).with_name("pixeldojo_api_key.txt")
    if not key and key_file.is_file():
        key = key_file.read_text(encoding="utf-8").strip()
    return PixelDojo(key)


def upload_image(api, image):
    if len(image) != 1:
        raise ValueError("Select one image per generation")
    pixels = (image[0].detach().float().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return api.upload_bytes("frame.png", buffer.getvalue())


def generate(model, prompt="", image=None, video=None, **args):
    from comfy.model_management import throw_exception_if_processing_interrupted

    if not model.startswith("p-image"):
        # Fail before uploading or charging on older hosts without native VIDEO.
        from comfy_api.latest import InputImpl, Types

        video_from_file = InputImpl.VideoFromFile
    api = client()
    throw_exception_if_processing_interrupted()
    if model != "p-video-upscale":
        if not prompt.strip():
            raise ValueError("Enter a prompt")
        args["prompt"] = prompt
    if image is not None:
        url = upload_image(api, image)
        if model == "p-image-edit":
            args["images"] = [url]
        else:
            args["image"] = url
    if video is not None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "clip.mp4"
            video.save_to(str(path), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
            args["video_url" if model == "grok-video-extend" else "video"] = api.upload(path)
    throw_exception_if_processing_interrupted()
    job = api.submit(model, **args)
    print("PixelDojo job", job["jobId"])
    url = api.wait(job, check_cancel=throw_exception_if_processing_interrupted)
    if model.startswith("p-image"):
        with (
            tempfile.TemporaryDirectory() as folder,
            Image.open(api.download(url, Path(folder) / "result")) as im,
        ):
            pixels = np.array(im.convert("RGB"), dtype=np.float32) / 255
            return (torch.from_numpy(pixels).unsqueeze(0),)
    result = Path(folder_paths.get_temp_directory()) / f"pixeldojo-{uuid.uuid4().hex}.mp4"
    result.parent.mkdir(parents=True, exist_ok=True)
    return (video_from_file(str(api.download(url, result))),)


class Media:
    CATEGORY = "PixelDojo"
    FUNCTION = "run"
    RETURN_TYPES = ("VIDEO",)
    required: ClassVar[dict] = {}
    optional: ClassVar[dict] = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": cls.required, "optional": cls.optional}

    def run(self, **inputs):
        return generate(self.model, **inputs)


class ImageNode(Media):
    model = "p-image"
    RETURN_TYPES = ("IMAGE",)
    required: ClassVar[dict] = {"prompt": PROMPT, "aspect_ratio": RATIO}


class EditImage(ImageNode):
    model = "p-image-edit"
    required: ClassVar[dict] = {"image": ("IMAGE",), "prompt": PROMPT}


class Video(Media):
    model = "p-video"
    required: ClassVar[dict] = {"prompt": PROMPT, "duration": SECONDS, "aspect_ratio": RATIO}
    optional: ClassVar[dict] = {"image": ("IMAGE",)}


class EditVideo(Media):
    model = "p-video-edit"
    required: ClassVar[dict] = {"video": ("VIDEO",), "prompt": PROMPT, "save_audio": ("BOOLEAN", {"default": True})}


class Extend(Media):
    model = "grok-video-extend"
    required: ClassVar[dict] = {
        "video": ("VIDEO",),
        "prompt": PROMPT,
        "extension_duration": ("INT", {"default": 5, "min": 2, "max": 10}),
    }


class Upscale(Media):
    model = "p-video-upscale"
    required: ClassVar[dict] = {"video": ("VIDEO",), "target": (["1080p", "720p", "2k", "4k"],)}


class Credits(Media):
    RETURN_TYPES = ("FLOAT",)

    @classmethod
    def IS_CHANGED(cls):
        return float("nan")

    def run(self):
        return (float(client().credits()),)


NODES = {
    "PixelDojoGenerateImage": (ImageNode, "Generate Image"),
    "PixelDojoEditImage": (EditImage, "Edit Image"),
    "PixelDojoGenerateVideo": (Video, "Generate Video / Animate Image"),
    "PixelDojoEditVideo": (EditVideo, "Edit Video"),
    "PixelDojoExtendVideo": (Extend, "Extend Video"),
    "PixelDojoUpscaleVideo": (Upscale, "Upscale Video"),
    "PixelDojoCredits": (Credits, "Credit Balance"),
}
