"""
PixelDojo ComfyUI Node
A ComfyUI extension for using PixelDojo's Flux API to generate high-quality images directly within ComfyUI workflows.

Repository: https://github.com/blovett80/ComfyUI-PixelDojo
License: MIT

The GitHub repository is the copy people install (ComfyUI Manager or git
clone). This file in the PixelDojo repo is a mirror: keep the two identical.
"""

import os
import json
import time
import requests
from PIL import Image
import io
import folder_paths
import torch
import numpy as np

# PixelDojo ComfyUI Node
class PixelDojoAPI:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True}),
                "model": (["flux-pro", "flux-1.1-pro", "flux-1.1-pro-ultra", "flux-dev-single-lora"], {"default": "flux-pro"}),
                "aspect_ratio": (["1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3"], {"default": "1:1"}),
                "num_outputs": ("INT", {"default": 1, "min": 1, "max": 4}),
                "api_key_override": ("STRING", {"default": ""}),
            },
            "optional": {
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "lora_weights": ("STRING", {"default": ""}),
                "lora_scale": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"
    CATEGORY = "PixelDojo"

    def get_api_key(self, api_key_override):
        # Check for API key override first
        if api_key_override:
            return api_key_override
            
        # Try to get from environment variable
        env_key = os.environ.get("PIXELDOJO_API_KEY")
        if env_key:
            return env_key
            
        # Try to read from a text file
        key_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pixeldojo_api_key.txt")
        if os.path.exists(key_file_path):
            with open(key_file_path, "r") as f:
                return f.read().strip()
                
        return None

    def generate(self, prompt, model, aspect_ratio, num_outputs=1, seed=None, api_key_override="", lora_weights="", lora_scale=0.7):
        api_key = self.get_api_key(api_key_override)
        if not api_key:
            raise ValueError("PixelDojo API key not found. Please set the PIXELDOJO_API_KEY environment variable, create a pixeldojo_api_key.txt file, or provide the key directly.")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        # Each node model name -> (public API model id, pinned FLUX variant).
        api_models = {
            "flux-pro": ("flux", "black-forest-labs/flux-pro"),
            "flux-1.1-pro": ("flux-1.1-pro", None),
            "flux-1.1-pro-ultra": ("flux-1.1-pro-ultra", None),
            "flux-dev-single-lora": ("flux", "black-forest-labs/flux-dev-lora"),
        }
        api_id, variant = api_models[model]

        payload = {
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "output_format": "png",
            "output_quality": 100,
        }
        if variant:
            payload["model"] = variant

        # Add optional parameters if provided
        if seed is not None and seed > 0:
            payload["seed"] = seed

        # Handle LoRA when using flux-dev-single-lora model
        if model == "flux-dev-single-lora" and lora_weights:
            payload["lora_weights"] = lora_weights
            payload["lora_scale"] = lora_scale

        def extract_image_url(img_data):
            """Safely extract image URL from various response formats"""
            if isinstance(img_data, str):
                return img_data
            elif isinstance(img_data, dict):
                if 'url' in img_data:
                    return img_data['url']
                # Try to find any key that might contain a URL
                for key, value in img_data.items():
                    if isinstance(value, str) and (value.startswith('http://') or value.startswith('https://')):
                        return value
            # If we can't extract a URL, return the original data for error reporting
            return str(img_data)

        def read(response):
            try:
                data = response.json()
            except ValueError:
                raise ValueError(f"API Error: {response.status_code}")
            if response.status_code >= 400:
                err = data.get("error")
                message = err.get("message") if isinstance(err, dict) else err
                raise ValueError(f"API Error: {message or response.status_code}")
            return data

        def run_once(body):
            # ?wait=60 holds the request until the image is done.
            data = read(requests.post(
                f"https://pixeldojo.ai/api/v1/models/{api_id}/run?wait=60",
                headers=headers,
                json=body,
                timeout=120,
            ))
            # Still running past the wait: poll the job, up to 10 more minutes.
            status_url = data.get("statusUrl") or f"https://pixeldojo.ai/api/v1/jobs/{data.get('jobId')}"
            for _ in range(120):
                if data.get("status") in ("completed", "failed"):
                    break
                time.sleep(5)
                data = read(requests.get(status_url, headers=headers, timeout=60))
            if data.get("status") == "failed":
                raise ValueError(f"API Error: {data.get('error') or 'The image could not be made.'}")
            if data.get("status") != "completed":
                raise ValueError(f"The image is still being made. Check {status_url}")
            return (data.get("output") or {}).get("images") or []

        try:
            # One run per image, as the old endpoint did. A failed image keeps
            # the ones already made (and paid for).
            urls = []
            errors = []
            for i in range(num_outputs):
                body = dict(payload)
                if "seed" in body:
                    body["seed"] = payload["seed"] + i
                try:
                    urls.extend(run_once(body))
                except (ValueError, requests.exceptions.RequestException) as e:
                    errors.append(str(e))
                    print(f"Image {i + 1} failed: {e}")
            if not urls:
                raise ValueError(errors[0] if errors else "No images found in API response")
            data = {"images": urls}

            # Process all returned images
            images = []
            for img_data in data.get("images", []):
                try:
                    img_url = extract_image_url(img_data)
                    
                    # Print the URL for debugging
                    print(f"Downloading image from: {img_url}")
                    
                    # Handle case where img_url might still be a dictionary string representation
                    if img_url.startswith("{") and img_url.endswith("}"):
                        try:
                            # Try to parse it as JSON and extract the URL
                            url_dict = json.loads(img_url.replace("'", "\""))
                            if isinstance(url_dict, dict) and 'url' in url_dict:
                                img_url = url_dict['url']
                                print(f"Extracted URL from dictionary string: {img_url}")
                        except json.JSONDecodeError:
                            # If it can't be parsed as JSON, we'll try to use it as is
                            print(f"Could not parse as JSON: {img_url}")
                    
                    img_response = requests.get(img_url)
                    if img_response.status_code != 200:
                        raise ValueError(f"Failed to download image from {img_url}, status code: {img_response.status_code}")
                    
                    image = Image.open(io.BytesIO(img_response.content))
                    
                    # Convert to RGB if image has alpha channel
                    if image.mode == 'RGBA':
                        image = image.convert('RGB')
                        
                    # Convert PIL image to torch tensor
                    image_np = np.array(image).astype(np.float32) / 255.0
                    image_tensor = torch.from_numpy(image_np)[None,]
                    images.append(image_tensor)
                except Exception as e:
                    raise ValueError(f"Error processing image {img_data}: {str(e)}")
            
            # If we have images, combine them into a batch
            if images:
                return (torch.cat(images, dim=0),)
            else:
                raise ValueError("No images returned from API")
                
        except requests.exceptions.RequestException as e:
            raise ValueError(f"Network error: {str(e)}")

# Add the node class to ComfyUI
NODE_CLASS_MAPPINGS = {
    "PixelDojoAPI": PixelDojoAPI
}

# Add descriptions
NODE_DISPLAY_NAME_MAPPINGS = {
    "PixelDojoAPI": "PixelDojo Image Generator"
} 