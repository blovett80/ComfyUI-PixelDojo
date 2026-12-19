# ComfyUI-PixelDojo

Generate a still, edit it, animate it, and process the clip using native ComfyUI connections. PixelDojo runs the models remotely. Existing workflows using the PixelDojo Image Generator (Flux and LoRA) can keep using it.

## Install or update

Use a recent ComfyUI with native VIDEO support (tested with 0.49.0), Python 3.10+ and a [PixelDojo API key](https://pixeldojo.ai/api-platform). From the ComfyUI directory, run one of these commands.

```sh
# First install
git clone https://github.com/blovett80/ComfyUI-PixelDojo custom_nodes/ComfyUI-PixelDojo
# Update an existing Git installation
git -C custom_nodes/ComfyUI-PixelDojo pull --ff-only
```

Alternatively, extract [ComfyUI-PixelDojo.zip](https://github.com/blovett80/ComfyUI-PixelDojo/releases/latest/download/ComfyUI-PixelDojo.zip) into `custom_nodes`. Keep just one copy of the extension. Back up any local key file before replacing a folder.

Set `PIXELDOJO_API_KEY` in the environment of the process running ComfyUI, or put the key alone in `custom_nodes/ComfyUI-PixelDojo/pixeldojo_api_key.txt`. The environment takes precedence. Restart ComfyUI and refresh the browser. Only use a server you trust. Anyone who can queue workflows on it can spend your credits.

## Try the nodes

Search for **PixelDojo**. Connect **Credit Balance** to **Preview Any** and queue once to verify your key without generating media.

| Node | Inputs | Output | PixelDojo model |
| --- | --- | --- | --- |
| Generate Image | Prompt and aspect ratio | IMAGE | p-image |
| Edit Image | One image and an instruction | IMAGE | p-image-edit |
| Generate Video / Animate Image | Prompt, seconds, aspect ratio and optional starting image | VIDEO | p-video |
| Edit Video | Clip, instruction and audio preference | VIDEO | p-video-edit |
| Extend Video | Clip, prompt and additional seconds | VIDEO | grok-video-extend |
| Upscale Video | Clip and target resolution | VIDEO | p-video-upscale |
| Credit Balance | None | FLOAT | Account credits |

For a first animation, connect **Generate Image → Generate Video / Animate Image → Save Video**. Describe the scene in the first prompt and the motion in the second. To process an existing clip, connect **Load Video → Edit Video → Save Video**. Attach Save Image or Save Video wherever you need a permanent copy. Intermediate videos use ComfyUI's temporary directory.

Each executed media node sends its prompt and any connected source media to PixelDojo and can spend credits. Use a single image (up to 50 MB encoded) or a short clip (up to 200 MB encoded). Individual models have additional limits. Upscale targets are approximate. A 1280 × 704 test clip produced 1940 × 1068 at the 1080p setting. Check the [model catalog](https://pixeldojo.ai/api/v1/models) for pricing. ComfyUI may reuse unchanged outputs. Interrupting a workflow stops local waiting and may leave a billable remote job running. Check your jobs before retrying.

## Examples

The [basic](workflows/basic_pixeldojo.json), [advanced](workflows/advanced_pixeldojo.json) and [LoRA](workflows/lora_pixeldojo.json) workflows use the original Flux node. Leave its legacy `api_key_override` blank. Values entered there can appear in saved workflows and metadata. The seven new nodes have no key widget.

The files under [workflows/api](workflows/api) are complete HTTP request bodies for ComfyUI's local queue. Use them from the extension directory with a running server. This example checks credits only.

```sh
curl -fsS -H 'Content-Type: application/json' --data-binary @workflows/api/credits.json http://127.0.0.1:8188/prompt
```

Read the result at `/history/<prompt_id>`. To run a paid example, substitute `text-to-video.json` (one generation) or `media.json` (six generations). The latter generates a camper van, changes its color, animates it, then edits, extends and upscales the animation in three separate branches. Look in ComfyUI's `output/dojo` directory.

## Offline test

With FFmpeg on PATH, run `python tests/check_nodes.py` using ComfyUI's Python environment. Set `COMFYUI_ROOT` to your ComfyUI checkout if installed outside custom_nodes. The test uses local media and mocks PixelDojo requests.

[Report an issue](https://github.com/blovett80/ComfyUI-PixelDojo/issues) with your ComfyUI version and the error message. Remove credentials and private media links first.

[MIT license](LICENSE)
