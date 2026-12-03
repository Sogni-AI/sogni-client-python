"""Ming Image 0.2 Design-Layer request and result contracts."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from .utils import _is_finite_number, _is_safe_integer, json_utf8

MING_LAYER_MODEL_ID = "ming_image_02_design_layer_int8_convrot"
_MODEL = "Ming Image 0.2 Design-Layer"
# ECMAScript String.trim whitespace (the reference client validates descriptions with trim).
_TRIM = "\t\n\v\f\r \xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"


class _Description(TypedDict):
    description: str


class MingLayerPart(_Description, total=False):
    name: str
    box: list[int]


class MingLayerOptions(TypedDict, total=False):
    mode: Literal["general", "rigging", "boxes"]
    bucket: Literal[512, 1024]
    layerCount: int
    layers: list[MingLayerPart]


class _PlanSource(TypedDict):
    source_image_url: str
    mode: Literal["rigging", "general"]


class MingLayerPlanRequest(_PlanSource, total=False):
    layerCount: int


class _Indices(TypedDict):
    index: int
    zIndex: int


class _ResultLayer(_Indices, total=False):
    name: str


class MingLayerSet(TypedDict):
    primaryRole: Literal["composite"]
    width: int
    height: int
    layers: list[_ResultLayer]


def validate_recipe(params: dict[str, Any]) -> None:
    if "outputFormat" in params and params["outputFormat"] != "png":
        raise ValueError(f"{_MODEL} outputs transparent PNG layers")
    count = params.get("numberOfMedia")
    if count is not None and (count != 1 or isinstance(count, bool)):
        raise ValueError(f"{_MODEL} requires one output job")
    for key, value, message in (
        ("steps", 12, "uses 12 steps"),
        ("guidance", 2, "uses guidance 2"),
        ("sampler", "euler", "uses the euler sampler"),
        ("scheduler", "simple", "uses the simple scheduler"),
    ):
        if key in params and params[key] != value:
            raise ValueError(f"{_MODEL} {message}")
    if "startingImageStrength" in params:
        raise ValueError(f"{_MODEL} does not take starting image strength")


def validate_options(options: Any, counts: dict | None) -> None:
    if not isinstance(options, dict) or options.keys() - {"mode", "bucket", "layerCount", "layers"}:
        raise ValueError("Invalid mingLayers options")
    mode = options.get("mode", "general")
    if mode not in ("general", "rigging", "boxes"):
        raise ValueError("mingLayers.mode must be general, rigging or boxes")
    bucket = options.get("bucket")
    if "bucket" in options and bucket not in (512, 1024):
        raise ValueError("mingLayers.bucket must be 512 or 1024")
    layers = options.get("layers")
    if "layers" in options and (not isinstance(layers, list) or not layers):
        raise ValueError("mingLayers.layers must be a nonempty ordered list")
    if mode != "general" and not layers:
        raise ValueError(f"mingLayers {mode} mode requires an ordered layer list")
    count = options.get("layerCount", len(layers) if layers else 6)
    if not _is_safe_integer(count) or count < 1 or (layers and len(layers) != count):
        raise ValueError(
            "mingLayers.layerCount must be a positive integer matching the ordered list"
        )
    if not layers and count > 6:
        raise ValueError(
            "Count-only requests support up to 6 layers. Supply an ordered list for more."
        )
    if not 3 <= count <= 8:
        raise ValueError(f"{_MODEL} supports 3 to 8 layers")
    if bucket is not None and counts is not None:
        if count not in counts.get(int(bucket), counts.get(str(int(bucket)), [])):
            raise ValueError(
                f"{_MODEL} has no qualified price for bucket {int(bucket)} with {int(count)} layers"
            )
    for i, part in enumerate(layers or [], start=1):
        if (
            not isinstance(part, dict)
            or part.keys() - {"name", "description", "box"}
            or not isinstance(part.get("description"), str)
            or not part["description"].strip(_TRIM)
            or ("name" in part and not isinstance(part["name"], str))
        ):
            raise ValueError(f"Invalid description or name for layer {i}")
        if "name" in part and len(json_utf8(part["name"])) > 1024:
            raise ValueError(f"Name for layer {i} exceeds 1024 encoded bytes")
        if "box" in part:
            box = part["box"]
            if (
                mode != "boxes"
                or not isinstance(box, (list, tuple))
                or len(box) != 4
                or not all(_is_safe_integer(v) and 0 <= v <= 999 for v in box)
                or box[0] >= box[2]
                or box[1] >= box[3]
            ):
                raise ValueError(f"Invalid xyxy box for layer {i}")
        elif mode == "boxes" and i < count:
            raise ValueError(f"Missing foreground box for layer {i}")


def pricing_inputs(options: MingLayerOptions) -> dict:
    """The quote uses only the selected settings and the shape of the ordered list."""
    result = {}
    if "bucket" in options:
        result["bucket"] = int(options["bucket"])
    if "mode" in options:
        result["mode"] = options["mode"]
    parts = options.get("layers", [])
    if "layerCount" in options or parts:
        result["layerCount"] = int(options.get("layerCount", len(parts)))
    result.update(hasOrderedList=bool(parts), hasBoxes=any("box" in p for p in parts))
    return result


def catalog_options(tier: dict) -> dict:
    result = {
        "mingLayerModes": tier.get("mingLayerModes") or [],
        "mingLayerPlan": tier.get("mingLayerPlan") is True,
    }
    table = (tier.get("mingLayerPricing") or {}).get("warmSecondsByBucketAndLayerCount")
    if isinstance(table, dict):
        counts = {}
        for bucket in (512, 1024):
            cells = table.get(str(bucket), table.get(bucket))
            if isinstance(cells, dict):
                counts[bucket] = sorted(
                    int(count)
                    for count, seconds in cells.items()
                    if _is_finite_number(seconds) and seconds > 0
                )
        result["mingLayerCounts"] = counts
    return result


def layer_set_from_result(raw: Any) -> MingLayerSet | None:
    if not isinstance(raw, dict) or raw.get("primaryRole") != "composite":
        return None
    if not all(_is_safe_integer(raw.get(k)) and raw[k] > 0 for k in ("width", "height")):
        return None
    parts = raw.get("layers")
    if not isinstance(parts, list) or not parts:
        return None
    layers: list[_ResultLayer] = []
    for i, part in enumerate(parts):
        if (
            not isinstance(part, dict)
            or not _is_safe_integer(part.get("index"))
            or part["index"] != i + 1
            or not _is_safe_integer(part.get("zIndex"))
            or part["zIndex"] != len(parts) - i
            or ("name" in part and not isinstance(part["name"], str))
        ):
            return None
        layer: _ResultLayer = {"index": i + 1, "zIndex": len(parts) - i}
        if "name" in part:
            layer["name"] = part["name"]
        layers.append(layer)
    return {
        "primaryRole": "composite",
        "width": raw["width"],
        "height": raw["height"],
        "layers": layers,
    }


def layer_set_from_raw_job(model_id: str | None, job: dict) -> MingLayerSet | None:
    if (
        model_id == MING_LAYER_MODEL_ID
        and job.get("status") == "jobCompleted"
        and job.get("reason") != "artistCanceled"
        and not (job.get("triggeredNSFWFilter") and not job.get("nsfwDetected"))
        and isinstance(job.get("result"), dict)
    ):
        return layer_set_from_result(job["result"].get("layerSet"))
    return None
