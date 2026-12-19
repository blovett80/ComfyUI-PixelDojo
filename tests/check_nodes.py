import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(os.getenv("COMFYUI_ROOT", root.parents[1])))
from comfy_api.latest import InputImpl
from PIL import Image

spec = importlib.util.spec_from_file_location("dojo", root / "__init__.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["dojo"] = mod
spec.loader.exec_module(mod)
nodes = mod.NODE_CLASS_MAPPINGS
assert "PixelDojoAPI" in nodes
with (
    tempfile.TemporaryDirectory() as tmp,
    patch.object(mod.media, "PixelDojo") as client,
    patch.object(mod.media.folder_paths, "get_temp_directory", return_value=tmp),
):
    with (
        patch.object(mod.media, "__file__", str(Path(tmp) / "media.py")),
        patch.dict(os.environ, {"PIXELDOJO_API_KEY": ""}),
    ):
        (Path(tmp) / "pixeldojo_api_key.txt").write_text("from-file\n")
        mod.media.client()
        client.assert_called_with("from-file")
        os.environ["PIXELDOJO_API_KEY"] = "from-env"
        mod.media.client()
        client.assert_called_with("from-env")
    api = client.return_value
    api.upload.return_value = api.upload_bytes.return_value = (
        "https://example.test/source"
    )
    api.submit.return_value = {"jobId": "mock"}
    api.credits.return_value = 10
    source = Path(tmp) / "source.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:s=64x64:r=24:d=1",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
    )

    def download(url, path):
        if path.suffix == ".mp4":
            shutil.copyfile(source, path)
        else:
            Image.new("RGB", (64, 64)).save(path, "PNG")
        return path

    api.download.side_effect = download

    def run(name, **kw):
        return nodes["PixelDojo" + name]().run(**kw)[0]

    image = run("GenerateImage", prompt="scene", aspect_ratio="1:1")
    assert image.shape == (1, 64, 64, 3)
    run("EditImage", image=image, prompt="rain")
    clip = run(
        "GenerateVideo", image=image, prompt="motion", duration=5, aspect_ratio="1:1"
    )
    assert isinstance(clip, InputImpl.VideoFromFile)
    run("EditVideo", video=clip, prompt="rain", save_audio=True)
    run("ExtendVideo", video=clip, prompt="pan", extension_duration=3)
    run("UpscaleVideo", video=clip, target="1080p")
    assert run("Credits") == 10
    run("GenerateVideo", prompt="waves", duration=2, aspect_ratio="16:9")
    assert "image" not in api.submit.call_args.kwargs
    assert api.submit.call_count == 7
    for inp in [
        {"prompt": " ", "aspect_ratio": "1:1"},
        {"image": image.repeat(2, 1, 1, 1), "prompt": "rain"},
    ]:
        try:
            run("EditImage" if "image" in inp else "GenerateImage", **inp)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid input accepted")
    assert api.submit.call_count == 7
    print("7 ComfyUI media nodes passed")
