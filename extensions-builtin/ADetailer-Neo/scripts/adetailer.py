import os
import re
import time
import traceback
from collections.abc import Sequence
from copy import copy
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from fastapi import FastAPI

    from modules.processing import StableDiffusionProcessingImg2Img as P

import gradio as gr
import numpy as np
from backend import args as forge_args
from lib_adetailer import (
    PredictOutput,
    __version__,
    get_models,
    mediapipe_predict,
    ultralytics_predict,
)
from lib_adetailer.args import (
    BBOX_SORTBY,
    BUILTIN_SCRIPT,
    INPAINT_BBOX_MATCH_MODES,
    SCRIPT_DEFAULT,
    ADetailerArgs,
    InpaintBBoxMatchMode,
    SkipImg2ImgOrig,
)
from lib_adetailer.controlnet import ControlNetExt, get_cn_models
from lib_adetailer.batch import BatchImg2Img, VERSION as BATCH_VERSION, compatible_groups, log, run_group, stopped
from lib_adetailer.mask import (
    filter_by_ratio,
    filter_k_by,
    has_intersection,
    is_all_black,
    mask_preprocess,
    sort_bboxes,
)
from lib_adetailer.opts import OptimalCropSize, dynamic_denoise_strength
from lib_adetailer.ui import WebuiInfo, adui, ordinal, suffix
from lib_adetailer.utils import ensure_pil_image, print
from lib_adetailer.utils.helper import (
    copy_extra_params,
    pause_total_tqdm,
    preserve_prompts,
)
from lib_adetailer.utils.p_method import (
    get_i,
    is_img2img_inpaint,
    is_inpaint_only_masked,
    is_skip_img2img,
    need_call_postprocess,
    need_call_process,
)
from PIL import Image, ImageChops

from modules import errors, images, paths, script_callbacks, scripts, shared
from modules.processing import (
    Processed,
    StableDiffusionProcessingImg2Img,
    create_binary_mask,
    create_infotext,
    process_images,
)
from modules.sd_models import checkpoint_tiles
from modules.sd_samplers import all_samplers as ALL_SAMPLERS
from modules.sd_schedulers import schedulers as ALL_SCHEDULERS
from modules.sd_vae import vae_dict
from modules.shared import opts, state

PARAMS_TXT = "params.txt"

adetailer_dir = Path(paths.models_path, "adetailer")
os.makedirs(adetailer_dir, exist_ok=True)

extra_models_dirs: str = opts.data.get("ad_extra_models_dir", "")
model_mapping = get_models(adetailer_dir, *extra_models_dirs.split("|"))

print(f"Initialized - Version: {__version__} ; {len(model_mapping)} Models")
log(f"LOADED: ADetailer-Neo {__version__}, patch={BATCH_VERSION}, file={__file__}")

txt2img_submit_button: gr.Button = None
img2img_submit_button: gr.Button = None


class AfterDetailerScript(scripts.Script):
    def __init__(self):
        self.controlnet_ext: ControlNetExt = None

    def __repr__(self):
        return f"{self.__class__.__name__}(version={__version__})"

    def title(self):
        return "ADetailer"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, is_img2img):
        num_models: int = opts.data.get("ad_max_models", 2)
        ad_model_list: list[str] = list(model_mapping.keys())
        sampler_names: list[str] = [sampler.name for sampler in ALL_SAMPLERS]
        scheduler_names: list[str] = [x.label for x in ALL_SCHEDULERS]
        checkpoint_list: list[str] = checkpoint_tiles(use_short=True)
        vae_list: list[str] = ["None", *sorted(vae_dict.keys())]

        webui_info = WebuiInfo(
            ad_model_list=ad_model_list,
            sampler_names=sampler_names,
            scheduler_names=scheduler_names,
            t2i_button=txt2img_submit_button,
            i2i_button=img2img_submit_button,
            checkpoints_list=checkpoint_list,
            vae_list=vae_list,
        )

        components, infotext_fields = adui(num_models, is_img2img, webui_info)

        self.infotext_fields = infotext_fields
        return components

    def _init_controlnet(self):
        assert self.controlnet_ext is None

        try:
            self.controlnet_ext = ControlNetExt()
        except Exception as e:
            errors.display(e, "init_controlnet")

    def update_controlnet_args(self, p: "P", args: ADetailerArgs):
        if self.controlnet_ext is None:
            self._init_controlnet()

        if self.controlnet_ext is not None and args.ad_controlnet_model != "None":
            self.controlnet_ext.update_scripts_args(
                p,
                model=args.ad_controlnet_model,
                module=args.ad_controlnet_module,
                weight=args.ad_controlnet_weight,
                guidance_start=args.ad_controlnet_guidance_start_end[0],
                guidance_end=args.ad_controlnet_guidance_start_end[1],
            )

    def is_ad_enabled(self, *args) -> bool:
        arg_list = [arg for arg in args if isinstance(arg, dict)]
        if not arg_list:
            return False

        ad_enabled = args[0] if isinstance(args[0], bool) else True
        not_none = False

        for arg in arg_list:
            try:
                adarg = ADetailerArgs(**arg)
            except ValueError as e:
                errors.display(e, "args")
                continue
            else:
                if not adarg.need_skip():
                    not_none = True
                    break

        return ad_enabled and not_none

    def set_skip_img2img(self, p: "P", *args):
        if (
            hasattr(p, "_ad_skip_img2img")
            or not hasattr(p, "init_images")
            or not p.init_images
        ):
            return

        if len(args) >= 2 and isinstance(args[1], bool):
            p._ad_skip_img2img = args[1]
        else:
            p._ad_skip_img2img = False

        if not p._ad_skip_img2img:
            return

        if is_img2img_inpaint(p):
            p._ad_disabled = True
            print('"Skip img2img" does not support Inpainting')
            return

        p._ad_orig = SkipImg2ImgOrig(
            steps=p.steps,
            sampler_name=p.sampler_name,
            width=p.width,
            height=p.height,
        )
        p.steps = 1
        p.denoising_strength = 0.0
        p.sampler_name = "Euler"
        p.width = 64
        p.height = 64

    def get_args(self, p: "P", *_args) -> list[ADetailerArgs]:
        args = [arg for arg in _args if isinstance(arg, dict)]

        if not args:
            message = f"[ADetailer]: Invalid arguments passed ({_args!r})"
            raise ValueError(message)

        if hasattr(p, "_ad_xyz"):
            args[0] = {**args[0], **p._ad_xyz}

        all_inputs: list[ADetailerArgs] = []

        for _, arg_dict in enumerate(args, 1):
            try:
                inp = ADetailerArgs(**arg_dict)
            except ValueError as e:
                errors.display(e, "validation")
                continue
            else:
                all_inputs.append(inp)

        if not all_inputs:
            msg = "[ADetailer]: No valid arguments found..."
            raise ValueError(msg)

        return all_inputs

    def extra_params(self, arg_list: list[ADetailerArgs]) -> dict:
        params = {}
        for n, args in enumerate(arg_list):
            params.update(args.extra_params(suffix=suffix(n)))
        params["ADetailer Version"] = __version__
        return params

    def prompt_blank_replacement(
        self, all_prompts: list[str], i: int, default: str
    ) -> str:
        if not all_prompts:
            return default
        if i < len(all_prompts):
            return all_prompts[i]
        j = i % len(all_prompts)
        return all_prompts[j]

    def _get_prompt(
        self,
        ad_prompt: str,
        all_prompts: list[str],
        i: int,
        default: str,
        replacements: list["PromptSR"],
    ) -> list[str]:
        prompts = re.split(r"\s*\[SEP\]\s*", ad_prompt)
        blank_replacement = self.prompt_blank_replacement(all_prompts, i, default)
        for n in range(len(prompts)):
            if not prompts[n]:
                prompts[n] = blank_replacement
            elif "[PROMPT]" in prompts[n]:
                prompts[n] = prompts[n].replace("[PROMPT]", blank_replacement)
            for pair in replacements:
                prompts[n] = prompts[n].replace(pair.s, pair.r)
        return prompts

    def get_prompt(self, p: "P", args: ADetailerArgs) -> tuple[list[str], list[str]]:
        i = get_i(p)
        prompt_sr = p._ad_xyz_prompt_sr if hasattr(p, "_ad_xyz_prompt_sr") else []

        prompt = self._get_prompt(
            ad_prompt=args.ad_prompt,
            all_prompts=p.all_prompts,
            i=i,
            default=p.prompt,
            replacements=prompt_sr,
        )
        negative_prompt = self._get_prompt(
            ad_prompt=args.ad_negative_prompt,
            all_prompts=p.all_negative_prompts,
            i=i,
            default=p.negative_prompt,
            replacements=prompt_sr,
        )

        return prompt, negative_prompt

    def get_seed(self, p: "P") -> tuple[int, int]:
        i = get_i(p)

        if not p.all_seeds:
            seed = p.seed
        elif i < len(p.all_seeds):
            seed = p.all_seeds[i]
        else:
            j = i % len(p.all_seeds)
            seed = p.all_seeds[j]

        if not p.all_subseeds:
            subseed = p.subseed
        elif i < len(p.all_subseeds):
            subseed = p.all_subseeds[i]
        else:
            j = i % len(p.all_subseeds)
            subseed = p.all_subseeds[j]

        return seed, subseed

    def get_width_height(self, p: "P", args: ADetailerArgs) -> tuple[int, int]:
        if args.ad_use_inpaint_width_height:
            width = args.ad_inpaint_width
            height = args.ad_inpaint_height
        elif hasattr(p, "_ad_orig"):
            width = p._ad_orig.width
            height = p._ad_orig.height
        else:
            width = p.width
            height = p.height

        return width, height

    def get_steps(self, p: "P", args: ADetailerArgs) -> int:
        if args.ad_use_steps:
            return args.ad_steps
        if hasattr(p, "_ad_orig"):
            return p._ad_orig.steps
        return p.steps

    def get_cfg_scale(self, p: "P", args: ADetailerArgs) -> float:
        return args.ad_cfg_scale if args.ad_use_cfg_scale else p.cfg_scale

    def get_sampler(self, p: "P", args: ADetailerArgs) -> str:
        if args.ad_use_sampler:
            if args.ad_sampler == "Use same sampler":
                return p.sampler_name
            return args.ad_sampler
        if hasattr(p, "_ad_orig"):
            return p._ad_orig.sampler_name
        return p.sampler_name

    def get_scheduler(self, p: "P", args: ADetailerArgs) -> str:
        if (not args.ad_use_sampler) or args.ad_scheduler == "Use same scheduler":
            return getattr(p, "scheduler", "Automatic")

        return args.ad_scheduler

    def get_override_settings(self, args: ADetailerArgs) -> dict[str, Any]:
        d = {}

        if args.ad_use_checkpoint and args.ad_checkpoint is not None:
            d["sd_model_checkpoint"] = args.ad_checkpoint

        if args.ad_use_vae and args.ad_vae is not None:
            if (name := args.ad_vae) == "None":
                d["sd_vae"] = name
            else:
                d["sd_vae"] = vae_dict[name]

        return d

    def get_initial_noise_multiplier(self, args: ADetailerArgs) -> float:
        return args.ad_noise_multiplier if args.ad_use_noise_multiplier else None

    @staticmethod
    def infotext(p: "P") -> str:
        return create_infotext(p, p.all_prompts, p.all_seeds, p.all_subseeds)

    def read_params_txt(self) -> str:
        params_txt = Path(paths.data_path, PARAMS_TXT)
        if params_txt.exists():
            return params_txt.read_text(encoding="utf-8")
        return ""

    def write_params_txt(self, content: str):
        params_txt = Path(paths.data_path, PARAMS_TXT)
        if params_txt.exists() and content:
            params_txt.write_text(content, encoding="utf-8")

    @staticmethod
    def script_args_copy(script_args: Sequence[ADetailerArgs]):
        _type: type[list] | type[tuple] = type(script_args)
        result = []

        for arg in script_args:
            try:
                a = copy(arg)
            except TypeError:
                a = arg
            result.append(a)

        return _type(result)

    def script_filter(self, p: "P", args: ADetailerArgs):
        script_runner = copy(p.scripts)
        if hasattr(script_runner, "callback_map"):
            script_runner.callback_map = {}
        script_args = self.script_args_copy(p.script_args)

        ad_only_selected_scripts = opts.data.get("ad_only_selected_scripts", True)
        if not ad_only_selected_scripts:
            return script_runner, script_args

        ad_script_names_string: str = opts.data.get("ad_script_names", SCRIPT_DEFAULT)
        ad_script_names = ad_script_names_string.split(",") + BUILTIN_SCRIPT.split(",")
        script_names_set = {
            name
            for script_name in ad_script_names
            for name in (script_name, script_name.strip())
        }

        if args.ad_controlnet_model != "None":
            script_names_set.add("controlnet")

        filtered_alwayson = []
        for script_object in script_runner.alwayson_scripts:
            filepath = script_object.filename
            filename = Path(filepath).stem
            if filename in script_names_set:
                filtered_alwayson.append(script_object)

        script_runner.alwayson_scripts = filtered_alwayson
        return script_runner, script_args

    def get_i2i_p(
        self, p: "P", args: ADetailerArgs, image: Image.Image,
        processing_cls=StableDiffusionProcessingImg2Img,
    ) -> StableDiffusionProcessingImg2Img:
        seed, subseed = self.get_seed(p)
        width, height = self.get_width_height(p, args)
        steps = self.get_steps(p, args)
        cfg_scale = self.get_cfg_scale(p, args)
        initial_noise_multiplier = self.get_initial_noise_multiplier(args)
        sampler_name = self.get_sampler(p, args)
        scheduler = self.get_scheduler(p, args)
        override_settings = self.get_override_settings(args)

        i2i = processing_cls(
            init_images=[image],
            resize_mode=0,
            denoising_strength=args.ad_denoising_strength,
            mask=None,
            mask_blur=args.ad_mask_blur,
            inpainting_fill=1,
            inpaint_full_res=args.ad_inpaint_only_masked,
            inpaint_full_res_padding=args.ad_inpaint_only_masked_padding,
            inpainting_mask_invert=0,
            initial_noise_multiplier=initial_noise_multiplier,
            sd_model=p.sd_model,
            outpath_samples=p.outpath_samples,
            outpath_grids=p.outpath_grids,
            prompt="",
            negative_prompt="",
            styles=p.styles,
            seed=seed,
            subseed=subseed,
            subseed_strength=p.subseed_strength,
            seed_resize_from_h=p.seed_resize_from_h,
            seed_resize_from_w=p.seed_resize_from_w,
            sampler_name=sampler_name,
            scheduler=scheduler,
            batch_size=1,
            n_iter=1,
            steps=steps,
            cfg_scale=cfg_scale,
            width=width,
            height=height,
            restore_faces=args.ad_restore_face,
            tiling=p.tiling,
            extra_generation_params=copy_extra_params(p.extra_generation_params),
            do_not_save_samples=True,
            do_not_save_grid=True,
            override_settings=override_settings,
        )

        i2i.cached_c = [None, None]
        i2i.cached_uc = [None, None]
        i2i.scripts, i2i.script_args = self.script_filter(p, args)
        i2i._ad_disabled = True
        i2i._ad_inner = True

        if args.ad_controlnet_model not in ["None", "Passthrough"]:
            self.update_controlnet_args(i2i, args)
        elif args.ad_controlnet_model == "None":
            i2i.control_net_disabled = True

        return i2i

    def save_image(self, p: "P", image, *, condition: str, suffix: str):
        if not opts.data.get(condition, False):
            return

        i = get_i(p)
        if p.all_prompts:
            i %= len(p.all_prompts)
            save_prompt = p.all_prompts[i]
        else:
            save_prompt = p.prompt
        seed, _ = self.get_seed(p)

        ad_save_images_dir: str = opts.data.get("ad_save_images_dir", "")

        if not ad_save_images_dir.strip():
            ad_save_images_dir = p.outpath_samples

        images.save_image(
            image=image,
            path=ad_save_images_dir,
            basename="",
            seed=seed,
            prompt=save_prompt,
            extension=opts.samples_format,
            info=self.infotext(p),
            p=p,
            suffix=suffix,
        )

    def get_ad_model(self, name: str):
        if name not in model_mapping:
            msg = f"[ADetailer]: Model {name!r} not found... Available models: {list(model_mapping.keys())}"
            raise ValueError(msg)
        return model_mapping[name]

    def sort_bboxes(self, pred: PredictOutput) -> PredictOutput:
        sortby = opts.data.get("ad_bbox_sortby", BBOX_SORTBY[0])
        sortby_idx = BBOX_SORTBY.index(sortby)
        return sort_bboxes(pred, sortby_idx)

    def pred_preprocessing(self, p: "P", pred: PredictOutput, args: ADetailerArgs):
        pred = filter_by_ratio(pred, args.ad_mask_min_ratio, args.ad_mask_max_ratio)
        pred = filter_k_by(pred, k=args.ad_mask_k, by=args.ad_mask_filter_method)
        pred = self.sort_bboxes(pred)
        masks = mask_preprocess(
            pred.masks,
            kernel=args.ad_dilate_erode,
            x_offset=args.ad_x_offset,
            y_offset=args.ad_y_offset,
            merge_invert=args.ad_mask_merge_invert,
        )

        _masked: bool = len(masks) > 0

        if _masked and is_img2img_inpaint(p) and is_inpaint_only_masked(p):
            image_mask = self.get_image_mask(p)
            masks = self.inpaint_mask_filter(image_mask, masks)
            if len(masks) == 0:
                print('No detected mask within "Only masked" Inpaint area...')

        return masks

    @staticmethod
    def i2i_prompts_replace(
        i2i, prompts: list[str], negative_prompts: list[str], j: int
    ):
        i1 = min(j, len(prompts) - 1)
        i2 = min(j, len(negative_prompts) - 1)
        prompt = prompts[i1]
        negative_prompt = negative_prompts[i2]
        i2i.prompt = prompt
        i2i.negative_prompt = negative_prompt

    @staticmethod
    def compare_prompt(extra_params: dict[str, Any], processed, n: int = 0):
        pt = "ADetailer prompt" + suffix(n)
        if pt in extra_params and extra_params[pt] != processed.all_prompts[0]:
            print(f'Applied {ordinal(n + 1)} - "{processed.all_prompts[0]}"')

        ng = "ADetailer negative prompt" + suffix(n)
        if ng in extra_params and extra_params[ng] != processed.all_negative_prompts[0]:
            print(f'Applied {ordinal(n + 1)} - "{processed.all_negative_prompts[0]}"')

    @staticmethod
    def get_i2i_init_image(p, pp: scripts.PostprocessImageArgs):
        if is_skip_img2img(p):
            return p.init_images[0]
        return pp.image

    @staticmethod
    def get_each_tab_seed(seed: int, i: int):
        use_same_seed = opts.data.get("ad_same_seed_for_each_tab", False)
        return seed if use_same_seed else seed + i

    @staticmethod
    def inpaint_mask_filter(
        img2img_mask: Image.Image, ad_mask: list[Image.Image]
    ) -> list[Image.Image]:
        assert all(img2img_mask.size == mask.size for mask in ad_mask)
        return [mask for mask in ad_mask if has_intersection(img2img_mask, mask)]

    @staticmethod
    def get_image_mask(p: "P") -> Image.Image:
        mask = p.image_mask
        mask = ensure_pil_image(mask, "L")
        if getattr(p, "inpainting_mask_invert", False):
            mask = ImageChops.invert(mask)
        mask = create_binary_mask(mask)

        width, height = p.width, p.height
        if is_skip_img2img(p) and hasattr(p, "init_images") and p.init_images:
            width, height = p.init_images[0].size
        return images.resize_image(p.resize_mode, mask, width, height)

    @staticmethod
    def get_dynamic_denoise_strength(
        denoise_strength: float, bbox: Sequence[Any], image_size: tuple[int, int]
    ):
        denoise_power = opts.data.get("ad_dynamic_denoise_power", 0)
        if denoise_power == 0:
            return denoise_strength

        modified_strength = dynamic_denoise_strength(
            denoise_power=denoise_power,
            denoise_strength=denoise_strength,
            bbox=bbox,
            image_size=image_size,
        )

        print(f"Dynamic Denoising: {denoise_strength:.2f} -> {modified_strength:.2f}")

        return modified_strength

    @staticmethod
    def get_optimal_crop_image_size(
        w: int, h: int, bbox: Sequence[Any]
    ) -> tuple[int, int]:
        calculate_optimal_crop: str = opts.data.get(
            "ad_match_inpaint_bbox_size",
            InpaintBBoxMatchMode.OFF.value,
        )

        optimal: tuple[int, int] = None

        match calculate_optimal_crop:
            case InpaintBBoxMatchMode.OFF.value:
                return (w, h)
            case InpaintBBoxMatchMode.STRICT.value:
                optimal = OptimalCropSize.strict(bbox)
            case InpaintBBoxMatchMode.FREE.value:
                optimal = OptimalCropSize.free(w, h, bbox)

        print(f"Inpaint Dimensions: {w}x{h} -> {optimal[0]}x{optimal[1]}")
        return optimal

    def fix_p2(
        self,
        p: "P",
        p2: "P",
        pp: scripts.PostprocessImageArgs,
        args: ADetailerArgs,
        pred: PredictOutput,
        j: int,
    ):
        seed, subseed = self.get_seed(p)
        p2.seed = self.get_each_tab_seed(seed, j)
        p2.subseed = self.get_each_tab_seed(subseed, j)
        p2.denoising_strength = self.get_dynamic_denoise_strength(
            p2.denoising_strength, pred.bboxes[j], pp.image.size
        )

        p2.cached_c = [None, None]
        p2.cached_uc = [None, None]

        if not args.ad_use_inpaint_width_height:
            p2.width, p2.height = self.get_optimal_crop_image_size(
                p2.width, p2.height, pred.bboxes[j]
            )

    def process(self, p: "P", *args):
        if getattr(p, "_ad_disabled", False):
            return

        if is_img2img_inpaint(p) and is_all_black(self.get_image_mask(p)):
            p._ad_disabled = True
            print("Inpainting with no Mask - ADetailer Disabled...")
            return

        if not self.is_ad_enabled(*args):
            p._ad_disabled = True
            return

        self.set_skip_img2img(p, *args)
        if getattr(p, "_ad_disabled", False):
            return

        arg_list = self.get_args(p, *args)

        if hasattr(p, "_ad_xyz_prompt_sr"):
            replaced_positive, replaced_negative = self.get_prompt(p, arg_list[0])
            arg_list[0].ad_prompt = replaced_positive[0]
            arg_list[0].ad_negative_prompt = replaced_negative[0]

        extra_params = self.extra_params(arg_list)
        p.extra_generation_params.update(extra_params)
        if opts.data.get("ad_batch_debug", True):
            log(f"PROCESS: enabled; generation batch_size={p.batch_size}, n_iter={p.n_iter}, requested AD cap={opts.data.get('ad_inpaint_batch_size', 8)}")

    def _postprocess_image_inner(
        self,
        p: "P",
        pp: scripts.PostprocessImageArgs,
        args: ADetailerArgs,
        *,
        n: int = 0,
    ) -> bool:
        if state.interrupted or state.skipped:
            return False

        i = get_i(p)

        i2i = self.get_i2i_p(p, args, pp.image)
        ad_prompts, ad_negatives = self.get_prompt(p, args)

        ad_model = self.get_ad_model(args.ad_model)

        if args.is_mediapipe():
            pred = mediapipe_predict(
                ad_model,
                image=pp.image,
                confidence=args.ad_confidence,
            )
        else:
            pred = ultralytics_predict(
                ad_model,
                image=pp.image,
                confidence=args.ad_confidence,
                device=shared.device,
                classes=args.ad_model_classes,
            )

        if pred.preview is None:
            print(f"Nothing detected on image {i + 1} with {ordinal(n + 1)} settings")
            return False

        masks = self.pred_preprocessing(p, pred, args)
        if not masks:
            return False

        shared.state.assign_current_image(pred.preview)

        self.save_image(
            p,
            pred.preview,
            condition="ad_save_previews",
            suffix="-ad-preview" + suffix(n, "-"),
        )

        steps = len(masks)
        processed = None
        state.job_count += steps

        if args.is_mediapipe():
            print(f"MediaPipe: {steps} Detected")

        p2 = copy(i2i)
        for j in range(steps):
            p2.image_mask = masks[j]
            p2.init_images[0] = ensure_pil_image(p2.init_images[0], "RGB")
            self.i2i_prompts_replace(p2, ad_prompts, ad_negatives, j)

            if re.match(r"^\s*\[SKIP\]\s*$", p2.prompt):
                continue

            self.fix_p2(p, p2, pp, args, pred, j)

            processed = process_images(p2)

            p2.close()

            if not processed.images:
                processed = None
                break

            self.compare_prompt(p.extra_generation_params, processed, n=n)
            p2 = copy(i2i)
            p2.init_images = [processed.images[0]]

        if processed is not None:
            pp.image = processed.images[0]
            return True

        return False

    def _batch_block_reason(self, p, arg_list):
        if p.batch_size < 2:
            return f"parent batch_size={p.batch_size}; Batch count is not Batch size"
        if p.restore_faces:
            return "parent Restore faces runs after batch hook"
        if is_skip_img2img(p) or is_img2img_inpaint(p):
            return "Skip img2img or parent inpaint mask"
        if not opts.overlay_inpaint:
            return "Forge overlay_inpaint is disabled"
        if getattr(p.sd_model, "is_wan", False) or any(getattr(forge_args.dynamic_args, name, False) for name in ("pid", "wan", "kontext", "edit")):
            return "special video/edit model"
        if not opts.data.get("ad_only_selected_scripts", True):
            return "Apply only selected scripts to ADetailer is disabled"
        if any(a.ad_controlnet_model != "None" for a in arg_list if not a.need_skip()):
            return "ControlNet or Passthrough active in an ADetailer tab"
        if p.scripts is not None:
            selected = set(opts.data.get("ad_script_names", SCRIPT_DEFAULT).split(","))
            selected.update(BUILTIN_SCRIPT.split(","))
            selected = {name.strip() for name in selected}
            for script in p.scripts.alwayson_scripts:
                name = Path(script.filename).stem
                if name not in selected:
                    continue
                if name == "soft_inpainting":
                    values = p.script_args[script.args_from:script.args_to]
                    if values and values[0]:
                        return "Soft Inpainting enabled"
                    continue
                for hook in ("before_process_init_images", "postprocess_maskoverlay", "on_mask_blend"):
                    if getattr(type(script), hook, None) is not getattr(scripts.Script, hook, None):
                        return f"selected script {name!r} overrides mask/crop callback {hook}"
        return None

    def _batch_detect(self, p, image, args, n):
        model = self.get_ad_model(args.ad_model)
        if args.is_mediapipe():
            pred = mediapipe_predict(model, image=image, confidence=args.ad_confidence)
        else:
            pred = ultralytics_predict(model, image=image, confidence=args.ad_confidence,
                                       device=shared.device, classes=args.ad_model_classes)
        if pred.preview is None:
            log(f"DETECT: tab={n+1}, image={get_i(p)+1}, no detections")
            return None, []
        masks = self.pred_preprocessing(p, pred, args)
        log(f"DETECT: tab={n+1}, image={get_i(p)+1}, masks={len(masks)} after filters")
        if masks:
            shared.state.assign_current_image(pred.preview)
            self.save_image(p, pred.preview, condition="ad_save_previews",
                            suffix="-ad-preview" + suffix(n, "-"))
        return pred, masks

    def _batch_images(self, p, original, arg_list, limit):
        """Advance each image independently, one mask round per tab at a time."""
        current = [image.copy() for image in original]
        changed = set()
        adaptive_limit = [limit]
        shared_resolution = opts.data.get("ad_batch_resolution_mode", "Shared") == "Shared"
        for n, args in enumerate(arg_list):
            if args.need_skip() or stopped():
                continue
            detected = []
            for i, image in enumerate(current):
                if stopped():
                    break
                p.batch_index = i
                pred, masks = self._batch_detect(p, image, args, n)
                detected.append((pred, masks, self.get_prompt(p, args)))
            failed = set()
            rounds = max((len(item[1]) for item in detected), default=0)
            log(f"TAB {n+1}: {sum(len(item[1]) for item in detected)} mask(s), {rounds} sequential mask round(s)")
            for j in range(rounds):
                if stopped():
                    break
                jobs = []
                for i, (pred, masks, prompts) in enumerate(detected):
                    if i in failed or j >= len(masks):
                        continue
                    p.batch_index = i
                    pp = scripts.PostprocessImageArgs(current[i], get_i(p))
                    task = self.get_i2i_p(p, args, current[i], processing_cls=BatchImg2Img)
                    task.image_mask = masks[j]
                    self.i2i_prompts_replace(task, *prompts, j)
                    if re.match(r"^\s*\[SKIP\]\s*$", task.prompt):
                        continue
                    # Preserve the original per-mask seed, resolution and strength.
                    self.fix_p2(p, task, pp, args, pred, j)
                    if hasattr(p.sd_model, "fix_dimensions"):
                        task.width, task.height = p.sd_model.fix_dimensions(task.width, task.height)
                    jobs.append((i, task))
                    log(f"JOB: tab={n+1}, image={i+1}, mask={j+1}, size={task.width}x{task.height}, seed={task.seed}")
                log(f"ROUND: tab={n+1}, mask={j+1}, ready={len(jobs)}, cap={adaptive_limit[0]}")
                for group in compatible_groups(jobs, adaptive_limit[0], shared_resolution):
                    if stopped():
                        break
                    result = run_group(group, process_images, lambda msg: log(f"SINGLE ERROR: {msg}"), adaptive_limit)
                    for i, image in result.items():
                        current[i] = image
                        changed.add(i)
                    # Like the old path, don't apply later masks in this tab when a mask fails.
                    failed.update(i for i, _ in group if i not in result)
        for i in changed:
            p.batch_index = i
            self.save_image(p, original[i], condition="ad_save_images_before", suffix="-ad-before")
        log(f"FINISHED: updated {len(changed)}/{len(original)} images; requested cap={limit}, final cap={adaptive_limit[0]}")
        return current

    def postprocess_batch_list(self, p, pp, *args, **kwargs):
        if getattr(p, "_ad_inner", False):
            return
        p._ad_batch_result = None
        p._ad_batch_reason = "batch hook reached but not initialized"
        limit = max(1, min(8, int(opts.data.get("ad_inpaint_batch_size", 8))))
        reason = None
        if getattr(p, "_ad_disabled", False) or not self.is_ad_enabled(*args):
            return
        log(f"HOOK postprocess_batch_list: iteration={p.iteration+1}, decoded images={len(pp.images)}, parent batch_size={p.batch_size}, AD cap={limit}")
        if limit == 1:
            reason = "AD inpaint batch size set to 1"
        elif len(pp.images) < 2:
            reason = f"only {len(pp.images)} decoded image(s) in this generation batch"
        elif stopped():
            reason = "generation stopped or skipped"
        arg_list = self.get_args(p, *args)
        if reason is None:
            reason = self._batch_block_reason(p, arg_list)
        if reason is not None:
            p._ad_batch_reason = reason
            log(f"LEGACY FALLBACK: {reason}")
            return
        started = time.perf_counter()
        params = self.read_params_txt()
        old_index = getattr(p, "batch_index", 0)
        try:
            original = [ensure_pil_image(Image.fromarray((255.0 * np.moveaxis(x.cpu().numpy(), 0, 2)).astype(np.uint8)), "RGB") for x in pp.images]
            p.batch_index = 0
            if need_call_postprocess(p):
                with preserve_prompts(p):
                    p.scripts.postprocess(copy(p), Processed(p, [], p.seed, ""))
            with pause_total_tqdm():
                result = self._batch_images(p, original, arg_list, limit)
            p._ad_batch_result = (p.iteration, original, result)
            p._ad_batch_reason = "batch prepared"
            log(f"HOOK COMPLETE: elapsed={time.perf_counter()-started:.2f}s")
        except Exception as exc:
            p._ad_batch_reason = f"batch prepare error: {type(exc).__name__}: {exc}"
            log(f"LEGACY FALLBACK: {p._ad_batch_reason}")
            if opts.data.get("ad_batch_debug", True):
                traceback.print_exc()
        finally:
            p.batch_index = old_index
            self.write_params_txt(params)

    def postprocess_image(self, p: "P", pp: scripts.PostprocessImageArgs, *args):
        if getattr(p, "_ad_disabled", False) or not self.is_ad_enabled(*args):
            return

        cached = getattr(p, "_ad_batch_result", None)
        batch_precalled = cached is not None and cached[0] == p.iteration
        if batch_precalled:
            _, originals, results = cached
            i = p.batch_index
            # A preceding per-image extension may have modified the image.
            # Never replace its work with an output based on stale pixels.
            if i < len(originals) and pp.image.size == originals[i].size and pp.image.tobytes() == originals[i].tobytes():
                pp.image = results[i]
                log(f"APPLY: image={i+1}, using cached batch result (no repeat inpaint)")
                if need_call_process(p):
                    with preserve_prompts(p):
                        copy_p = copy(p)
                        p.scripts.before_process(copy_p)
                        p.scripts.process(copy_p)
                    p._ad_batch_result = None
                return
            log(f"LEGACY FALLBACK: image={i+1} changed by another per-image script after batch hook")
        else:
            log(f"LEGACY IMAGE: {get_i(p)+1}; reason={getattr(p, '_ad_batch_reason', 'postprocess_batch_list NOT CALLED by Forge')}")

        pp.image = self.get_i2i_init_image(p, pp)
        pp.image = ensure_pil_image(pp.image, "RGB")
        init_image = copy(pp.image)
        arg_list = self.get_args(p, *args)
        params_txt_content = self.read_params_txt()

        if need_call_postprocess(p) and not batch_precalled:
            dummy = Processed(p, [], p.seed, "")
            with preserve_prompts(p):
                p.scripts.postprocess(copy(p), dummy)

        is_processed = False
        with pause_total_tqdm():
            for n, args in enumerate(arg_list):
                if args.need_skip():
                    continue
                is_processed |= self._postprocess_image_inner(p, pp, args, n=n)

        if is_processed and not is_skip_img2img(p):
            self.save_image(
                p, init_image, condition="ad_save_images_before", suffix="-ad-before"
            )

        if need_call_process(p):
            with preserve_prompts(p):
                copy_p = copy(p)
                p.scripts.before_process(copy_p)
                p.scripts.process(copy_p)
            p._ad_batch_result = None

        self.write_params_txt(params_txt_content)


def on_after_component(component: gr.components.Component, **kwargs):
    if (eid := getattr(component, "elem_id", None)) is None:
        return

    global txt2img_submit_button, img2img_submit_button
    if eid == "txt2img_generate":
        txt2img_submit_button = component
    elif eid == "img2img_generate":
        img2img_submit_button = component


# region Settings


def on_ui_settings():
    args = {"section": ("ADetailer", "ADetailer"), "category_id": "postprocessing"}

    shared.opts.add_option(
        "ad_inpaint_batch_size",
        shared.OptionInfo(
            default=8,
            label="Inpaint batch size (experimental)",
            component=gr.Slider,
            component_args={"minimum": 1, "maximum": 8, "step": 1},
            **args,
        ).info("1 = original mode; set 2–8 for compatible images. Fixed inpaint dimensions improve batching."),
    )

    shared.opts.add_option(
        "ad_batch_resolution_mode",
        shared.OptionInfo(default="Shared", label="Batch inpaint resolution mode", component=gr.Radio,
                          component_args={"choices": ["Shared", "Exact"]}, **args)
        .info("Shared = align compatible crops to one resolution; Exact = identical dimensions only"),
    )
    shared.opts.add_option(
        "ad_batch_debug",
        shared.OptionInfo(default=True, label="Batch debug (full error tracebacks)", **args),
    )

    shared.opts.add_option(
        "ad_max_models",
        shared.OptionInfo(
            default=4,
            label="Max Tabs",
            component=gr.Slider,
            component_args={"minimum": 1, "maximum": 8, "step": 1},
            **args,
        ).needs_reload_ui(),
    )

    shared.opts.add_option(
        "ad_extra_models_dir",
        shared.OptionInfo(
            default="",
            label="Extra paths to scan ADetailer models separated by vertical bars",
            component=gr.Textbox,
            component_args={"placeholder": "path/to/models|another/path/to/models"},
            **args,
        )
        .info("<b>i.e.</b> <code> | </code> ")
        .needs_reload_ui(),
    )

    shared.opts.add_option(
        "ad_save_images_dir",
        shared.OptionInfo(
            default="",
            label="Output directory for ADetailer images",
            component=gr.Textbox,
            **args,
        ),
    )

    shared.opts.add_option(
        "ad_save_previews",
        shared.OptionInfo(False, label="Save mask previews", **args),
    )

    shared.opts.add_option(
        "ad_save_images_before",
        shared.OptionInfo(False, label="Save images before ADetailer", **args),
    )

    shared.opts.add_option(
        "ad_only_selected_scripts",
        shared.OptionInfo(
            True,
            label="Apply only selected scripts to ADetailer",
            **args,
        ),
    )

    shared.opts.add_option(
        "ad_script_names",
        shared.OptionInfo(
            default=SCRIPT_DEFAULT,
            label="Names of Script to apply to ADetailer",
            component=gr.Textbox,
            component_args={"placeholder": "comma-separated list of script names"},
            **args,
        ),
    )

    shared.opts.add_option(
        "ad_bbox_sortby",
        shared.OptionInfo(
            default="None",
            label="Sort bounding boxes by",
            component=gr.Radio,
            component_args={"choices": BBOX_SORTBY},
            **args,
        ),
    )

    shared.opts.add_option(
        "ad_same_seed_for_each_tab",
        shared.OptionInfo(False, label="Use the same Seed for every tab", **args),
    )

    shared.opts.add_option(
        "ad_dynamic_denoise_power",
        shared.OptionInfo(
            default=0,
            label="Power Scaling for Dynamic Denoising Strength",
            component=gr.Slider,
            component_args={"minimum": -10, "maximum": 10, "step": 0.05},
            **args,
        )
        .info("Smaller areas get higher denoising, vice versa")
        .info('Maximum denoising strength is set by "Inpaint denoising strength"')
        .info("0 = disabled; 1 = linear; 2 - 4 = recommended"),
    )

    shared.opts.add_option(
        "ad_hd_yolo",
        shared.OptionInfo(
            False,
            label="Use 1024x1024 resolution for Ultralytics models",
            **args,
        ).info("default is 640x640"),
    )

    shared.opts.add_option(
        "ad_match_inpaint_bbox_size",
        shared.OptionInfo(
            default=InpaintBBoxMatchMode.STRICT.value,
            component=gr.Radio,
            component_args={"choices": INPAINT_BBOX_MATCH_MODES},
            label="Automatically match the inpainting resolution to the size of bounding box",
            **args,
        )
        .info('only affects when "Use separate Width/Height" is off')
        .html(
            """
<ul style="margin-left: 1.5em">
    <li><b>Off</b>: Use the original generation resolution</li>
    <li><b>Strict</b>: Use the bounding box aspect ratio at 1 MP</li>
    <li><b>Free</b>: Use the bounding box aspect ratio at the original resolution</li>
</ul>
                """
        ),
    )


# region X/Y/Z Grid


class PromptSR(NamedTuple):
    s: str
    r: str


def set_value(p: "P", x: Any, xs: list[Any], *, field: str):
    if not hasattr(p, "_ad_xyz"):
        p._ad_xyz = {}
    p._ad_xyz[field] = x


def search_and_replace_prompt(p: "P", x: str, xs: list[str], *, replace_main: bool):
    if replace_main:
        p.prompt = p.prompt.replace(xs[0], x)
        p.negative_prompt = p.negative_prompt.replace(xs[0], x)

    if not hasattr(p, "_ad_xyz_prompt_sr"):
        p._ad_xyz_prompt_sr = []
    p._ad_xyz_prompt_sr.append(PromptSR(s=xs[0], r=x))


def _grid_reference():
    for data in scripts.scripts_data:
        if data.script_class.__module__ in (
            "scripts.xyz_grid",
            "xyz_grid.py",
        ) and hasattr(data, "module"):
            return data.module

    raise SystemError("Could not find X/Y/Z Plot...")


def make_axis_on_xyz_grid():
    xyz_grid = _grid_reference()
    if any(x.label.startswith("[ADetailer]") for x in xyz_grid.axis_options):
        return

    model_list = ["None", *model_mapping.keys()]
    xyz_samplers = [sampler.name for sampler in ALL_SAMPLERS]
    xyz_schedulers = [scheduler.label for scheduler in ALL_SCHEDULERS]

    axis = [
        xyz_grid.AxisOption(
            "[ADetailer] ADetailer Detector",
            str,
            partial(set_value, field="ad_model"),
            choices=lambda: model_list,
        ),
        xyz_grid.AxisOption(
            "[ADetailer] ADetailer Prompt",
            str,
            partial(set_value, field="ad_prompt"),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] ADetailer Negative Prompt",
            str,
            partial(set_value, field="ad_negative_prompt"),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] Prompt S/R",
            str,
            partial(search_and_replace_prompt, replace_main=False),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] Prompt S/R (+ main prompt)",
            str,
            partial(search_and_replace_prompt, replace_main=True),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] Mask Dilation / Erosion",
            int,
            partial(set_value, field="ad_dilate_erode"),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] Inpaint Denoising Strength",
            float,
            partial(set_value, field="ad_denoising_strength"),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] CFG Scale",
            float,
            partial(set_value, field="ad_cfg_scale"),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] Inpaint Only Masked",
            str,
            partial(set_value, field="ad_inpaint_only_masked"),
            choices=lambda: ["True", "False"],
        ),
        xyz_grid.AxisOption(
            "[ADetailer] Inpaint Only masked padding",
            int,
            partial(set_value, field="ad_inpaint_only_masked_padding"),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] ADetailer Sampler",
            str,
            partial(set_value, field="ad_sampler"),
            choices=lambda: xyz_samplers,
        ),
        xyz_grid.AxisOption(
            "[ADetailer] ADetailer Scheduler",
            str,
            partial(set_value, field="ad_scheduler"),
            choices=lambda: xyz_schedulers,
        ),
        xyz_grid.AxisOption(
            "[ADetailer] Noise Multiplier",
            float,
            partial(set_value, field="ad_noise_multiplier"),
        ),
        xyz_grid.AxisOption(
            "[ADetailer] ControlNet Model",
            str,
            partial(set_value, field="ad_controlnet_model"),
            choices=lambda: get_cn_models(),
        ),
    ]

    xyz_grid.axis_options.extend(axis)


def on_before_ui():
    try:
        make_axis_on_xyz_grid()
    except Exception as e:
        errors.display(e, "xyz_grid")


# region API


def add_api_endpoints(_: gr.Blocks, app: "FastAPI"):
    @app.get("/adetailer/v1/version")
    async def version():
        return {"version": __version__}

    @app.get("/adetailer/v1/schema")
    async def schema():
        return ADetailerArgs.model_json_schema()

    @app.get("/adetailer/v1/ad_model")
    async def ad_model():
        return {"ad_model": list(model_mapping)}


script_callbacks.on_ui_settings(on_ui_settings)
script_callbacks.on_after_component(on_after_component)
script_callbacks.on_app_started(add_api_endpoints)
script_callbacks.on_before_ui(on_before_ui)
