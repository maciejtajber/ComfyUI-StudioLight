"""Lazy mode switch & source router for unified Create + Relight StudioLight workflows."""

from __future__ import annotations

MODE_RELIGHT = "💡 RELIGHT IMAGE"
MODE_CREATE = "✨ CREATE FROM PROMPT"

_RELIGHT_ALIASES = {MODE_RELIGHT, "RELIGHT PHOTO", "Relight Loaded Image"}
_CREATE_ALIASES = {MODE_CREATE, "CREATE FROM PROMPT", "Create Base Plate"}


def _normalize_mode(mode: str) -> str:
    if mode in _RELIGHT_ALIASES:
        return MODE_RELIGHT
    if mode in _CREATE_ALIASES:
        return MODE_CREATE
    raise ValueError(
        f"StudioLightSourceSelect: unknown mode {mode!r}. "
        f"Expected {MODE_RELIGHT!r} or {MODE_CREATE!r}."
    )


class StudioLightModeSwitch:
    """Top-left Master Mode Switch for unified StudioLight workflows.

    Outputs the active workflow mode (`RELIGHT PHOTO` or `CREATE FROM PROMPT`)
    and pairs with `web/source_select.js` to draw a tactile two-button switch
    that live-mutes the unused branch on the ComfyUI canvas.
    """

    MODES = (MODE_RELIGHT, MODE_CREATE)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (list(cls.MODES), {"default": MODE_RELIGHT}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("mode",)
    FUNCTION = "get_mode"
    CATEGORY = "StudioLight"

    def get_mode(self, mode: str = MODE_RELIGHT):
        return (_normalize_mode(mode),)


class StudioLightSourceSelect:
    """Lazy source router between `RELIGHT PHOTO` (LoadImage) and `CREATE FROM PROMPT` (Pass 1).

    Uses ComfyUI's native lazy input evaluation (`check_lazy_status`) so only the
    selected branch is evaluated on the backend, even in headless/API runs.
    """

    MODES = (MODE_RELIGHT, MODE_CREATE)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": ("STRING", {"default": MODE_RELIGHT}),
            },
            "optional": {
                "created_plate": ("IMAGE", {"lazy": True}),
                "loaded_image": ("IMAGE", {"lazy": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "active_source")
    FUNCTION = "select"
    CATEGORY = "StudioLight"

    def check_lazy_status(self, mode=MODE_RELIGHT, created_plate=None, loaded_image=None):
        norm = _normalize_mode(mode)
        if norm == MODE_RELIGHT:
            return [] if loaded_image is not None else ["loaded_image"]
        return [] if created_plate is not None else ["created_plate"]

    def select(self, mode=MODE_RELIGHT, created_plate=None, loaded_image=None):
        norm = _normalize_mode(mode)
        if norm == MODE_RELIGHT:
            if loaded_image is None:
                raise ValueError(
                    "StudioLightSourceSelect: '💡 RELIGHT IMAGE' requires an image connected to 'loaded_image'."
                )
            return (loaded_image, norm)

        if created_plate is None:
            raise ValueError(
                "StudioLightSourceSelect: '✨ CREATE FROM PROMPT' requires an image connected to 'created_plate'."
            )
        return (created_plate, norm)


NODE_CLASS_MAPPINGS = {
    "StudioLightModeSwitch": StudioLightModeSwitch,
    "StudioLightSourceSelect": StudioLightSourceSelect,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StudioLightModeSwitch": "StudioLight Mode Switch (Relight / Create)",
    "StudioLightSourceSelect": "StudioLight Source Router",
}
