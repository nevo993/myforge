"""Experimental per-image-mask batching for Forge Neo.

Keep Forge's own img2img initialization (crop, mask rounding/blur, VAE,
conditioning and overlay) for each item, then concatenate the tensors. The
normal Forge sampler receives the entire batch in one call. Only composition
is deferred, because Forge's paste_to is a single rectangle, not a list.
"""

from collections import defaultdict
from copy import copy
import builtins
import gc
import re
import time
import traceback

import torch
from modules import devices
from modules.processing import StableDiffusionProcessingImg2Img, apply_overlay
from modules.shared import opts, state

VERSION = "2026-12-31-debug2"


def log(message):
    builtins.print(f"[AD-BATCH] {message}", flush=True)


def memory_info():
    try:
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return f"VRAM free={free / 2**30:.2f} GiB / {total / 2**30:.2f} GiB, allocated={torch.cuda.memory_allocated() / 2**30:.2f} GiB"
    except Exception:
        pass
    return "VRAM telemetry unavailable"


def stopped():
    return state.interrupted or state.skipped or getattr(state, "stopping_generation", False)


class BatchImg2Img(StableDiffusionProcessingImg2Img):
    _ad_batch_masks = None

    def init(self, all_prompts, all_seeds, all_subseeds):
        if self._ad_batch_masks is None:
            return super().init(all_prompts, all_seeds, all_subseeds)

        count = len(self._ad_batch_masks)
        if len(self.init_images) != count or self.batch_size != count:
            raise RuntimeError("ADetailer batch inputs do not match")

        latents, masks, nmasks, conditions = [], [], [], []
        corrections, composition = [], []
        self._ad_composition = composition

        for i, (image, mask) in enumerate(zip(self.init_images, self._ad_batch_masks)):
            if stopped():
                raise RuntimeError("ADetailer batch interrupted")
            item = copy(self)
            item.batch_size = 1
            item.init_images = [image]
            item.image_mask = mask
            item.mask = item.nmask = item.init_latent = None
            item.overlay_images = item.mask_for_overlay = item.paste_to = None
            item.color_corrections = None
            item.extra_generation_params = dict(self.extra_generation_params)
            # A script with per-crop hooks is not eligible for this path.
            # Global script callbacks run once on the parent batch instead.
            item.scripts_value = None
            StableDiffusionProcessingImg2Img.init(
                item, all_prompts[i:i+1], all_seeds[i:i+1], all_subseeds[i:i+1]
            )
            if item.mask is None or item.nmask is None or item.init_latent.shape[0] != 1:
                raise RuntimeError("Forge did not initialize an independent mask")
            if item.mask.shape != item.init_latent.shape or item.nmask.shape != item.init_latent.shape:
                raise RuntimeError("Unsupported latent mask shape")
            latents.append(item.init_latent)
            masks.append(item.mask)
            nmasks.append(item.nmask)
            conditions.append(item.image_conditioning)
            if item.color_corrections:
                corrections.extend(item.color_corrections)
            composition.append((item.paste_to, item.overlay_images[0] if item.overlay_images else None))
            self.sampler = item.sampler
            self.is_using_inpainting_conditioning = item.is_using_inpainting_conditioning
            self.extra_generation_params.update(item.extra_generation_params)
            if i == 0:
                self.init_img_hash = item.init_img_hash

        self.init_latent = torch.cat(latents, dim=0)
        self.mask = torch.cat(masks, dim=0)
        self.nmask = torch.cat(nmasks, dim=0)
        self.image_conditioning = torch.cat(conditions, dim=0)
        self.color_corrections = corrections or None
        # Forge's output loop must not use a shared crop rectangle/overlay.
        self.overlay_images = self.mask_for_overlay = self.paste_to = None
        log(f"INIT OK: latent={tuple(self.init_latent.shape)}, mask={tuple(self.mask.shape)}, conditioning={tuple(self.image_conditioning.shape)}, device={self.init_latent.device}, {memory_info()}")

    def sample(self, conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts):
        if self._ad_batch_masks is not None:
            log(f"SAMPLER ENTER: batch_size={self.batch_size}, actual latent batch={self.init_latent.shape[0]}, seeds={len(seeds)} (one sampling run)")
        result = super().sample(conditioning, unconditional_conditioning, seeds, subseeds, subseed_strength, prompts)
        if self._ad_batch_masks is not None:
            log(f"SAMPLER EXIT: output shape={getattr(result, 'shape', None)}")
        return result

    def composite_results(self, results):
        if len(results) != len(self._ad_composition):
            raise RuntimeError("Forge returned an unexpected number of images")
        if not opts.overlay_inpaint:
            return results
        return [apply_overlay(result, rect, overlay)[0]
                for result, (rect, overlay) in zip(results, self._ad_composition)]


def compatible_groups(jobs, limit, shared_resolution=False):
    """Only batch equal resolutions, denoising and extra-network tags.

    Jobs are (image index, single-image processing template). Forge uses only
    the first prompt's extra-network configuration, so tags must agree.
    """
    groups = defaultdict(list)
    for job in jobs:
        p = job[1]
        tags = tuple(re.findall(r"<[^<>]+>", p.prompt))
        key = (None if shared_resolution else (p.width, p.height), p.denoising_strength, p.steps, p.cfg_scale,
               p.sampler_name, getattr(p, "scheduler", None), tags)
        groups[key].append(job)
    log(f"GROUPING: {len(jobs)} job(s), {len(groups)} compatible group(s), cap={limit}, resolution={'shared' if shared_resolution else 'exact'}")
    for group_no, group in enumerate(groups.values(), 1):
        log(f"GROUP {group_no}: images={[i+1 for i, _ in group]}, dimensions={[f'{p.width}x{p.height}' for _,p in group]}, strength={group[0][1].denoising_strength:.4f}, network tag count={len(re.findall(r'<[^<>]+>', group[0][1].prompt))}")
        for start in range(0, len(group), limit):
            chunk = group[start:start + limit]
            if shared_resolution and len(chunk) > 1:
                width, height = max(p.width for _,p in chunk), max(p.height for _,p in chunk)
                if any((p.width,p.height) != (width,height) for _,p in chunk):
                    aligned = []
                    for i, p in chunk:
                        task = copy(p)
                        task._ad_original_size = (p.width, p.height)
                        task.width, task.height = width, height
                        aligned.append((i, task))
                    log(f"ALIGN SIZE: {[i+1 for i,_ in chunk]} -> {width}x{height} (shared resolution mode)")
                    chunk = aligned
            yield chunk


def fresh_processing(template):
    p = copy(template)
    p.init_images = list(template.init_images)
    p.override_settings = dict(template.override_settings)
    p.extra_generation_params = dict(template.extra_generation_params)
    p.cached_c, p.cached_uc = [None, None], [None, None]
    p.latents_after_sampling, p.pixels_after_sampling, p.extra_result_images = [], [], []
    p.comments = {}
    return p


def run_group(jobs, process_images, on_error, adaptive_limit=None):
    """Retry a failed batch in smaller groups; never publish partial results."""
    if not jobs or stopped():
        return {}
    count = len(jobs)
    if adaptive_limit is not None and count > adaptive_limit[0]:
        log(f"CAP: group={count}, using current configured/adaptive cap={adaptive_limit[0]}")
        result = {}
        start = 0
        while start < count:
            end = min(count, start + adaptive_limit[0])
            result.update(run_group(jobs[start:end], process_images, on_error, adaptive_limit))
            start = end
        return result
    p = fresh_processing(jobs[0][1])
    before_count, before_no = state.job_count, state.job_no
    state.job_count += 1
    failure = None
    started = time.perf_counter()
    try:
        if count == 1 and hasattr(p, "_ad_original_size"):
            p.width, p.height = p._ad_original_size
        if count > 1:
            templates = [job[1] for job in jobs]
            p.batch_size = count
            p.init_images = [item.init_images[0] for item in templates]
            p._ad_batch_masks = [item.image_mask for item in templates]
            p.prompt = [item.prompt for item in templates]
            p.negative_prompt = [item.negative_prompt for item in templates]
            p.seed = [item.seed for item in templates]
            p.subseed = [item.subseed for item in templates]
        log(f"START: actual batch_size={count}, images={[i+1 for i,_ in jobs]}, size={p.width}x{p.height}, steps={p.steps}, strength={p.denoising_strength:.4f}, {memory_info()}")
        processed = process_images(p)
        if stopped():
            return {}
        first = getattr(processed, "index_of_first_image", 0)
        result = processed.images[first:]
        if count > 1:
            result = p.composite_results(result)
        elif result:
            result = result[:1]
        if len(result) != count:
            raise RuntimeError(f"Expected {count} inpaint outputs, got {len(result)}")
        log(f"SUCCESS: x{count}, outputs={len(result)}, elapsed={time.perf_counter()-started:.2f}s")
        return {job[0]: image for job, image in zip(jobs, result)}
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        log(f"ERROR: x{count}, {failure}")
        if opts.data.get("ad_batch_debug", True):
            traceback.print_exc()
    finally:
        p.close()
        # Remove potentially large references before an OOM retry.
        p.init_latent = p.mask = p.nmask = p.image_conditioning = None
        p.latents_after_sampling = []

    del p
    state.job_count, state.job_no = before_count, before_no
    if stopped():
        return {}
    if count == 1:
        on_error(failure)
        return {}
    is_oom = "out of memory" in failure.lower() or "oom" in failure.lower() or "outofmemory" in failure.lower()
    gc.collect()
    devices.torch_gc()
    middle = count // 2
    if adaptive_limit is not None:
        adaptive_limit[0] = min(adaptive_limit[0], max(1, middle))
    log(f"REDUCE: x{count} -> x{middle} + x{count-middle}; reason={'VRAM/OOM' if is_oom else 'processing error'}; cap={adaptive_limit[0] if adaptive_limit else middle}; {memory_info()}")
    return {**run_group(jobs[:middle], process_images, on_error, adaptive_limit),
            **run_group(jobs[middle:], process_images, on_error, adaptive_limit)}
