"""
SimpleImageAccumulator – a ComfyUI node that collects IMAGE batches across
multiple queue presses and is resilient to ComfyUI server restarts.

Persistence strategy
--------------------
• Class-level dict  (_states)   – survives multiple queue presses within one
                                  ComfyUI session (no re-instantiation problem).
• Disk cache  (torch .pt file)  – survives a full ComfyUI restart; each node
                                  instance gets its own file keyed by unique_id.

Behaviour
---------
reset=False  →  rolling-window mode
  Every image is appended. If max_images > 0, oldest are dropped to fit.

reset=True   →  capture mode  (max_images MUST be > 0)
  The node stores batch_target = max_images at the moment capture begins.
  • While len(buf) < batch_target : keep collecting.
  • Once len(buf) >= batch_target  : the NEXT incoming image triggers a wipe
    and starts a fresh capture with the current max_images value.
  This means switching folders (and therefore max_images) automatically
  triggers a clean wipe — no manual index wiring required.

Inputs
------
image       IMAGE    Tensor(s) to add to the buffer this run.
reset       BOOLEAN  Capture trigger (leave ON to keep re-capturing batches).
max_images  INT      How many images to capture per batch. 0 = unlimited
                     rolling window (only meaningful when reset=False).

Outputs
-------
images  IMAGE list   Every image currently in the buffer (oldest → newest).
count   INT          How many images are in the buffer after this run.
"""

import os
import torch

# Cache files are stored in a subfolder next to this module so they survive
# restarts and remain easy to find / delete manually if needed.
_CACHE_DIR = os.path.join(os.path.dirname(__file__), "_accumulator_cache")


class SimpleImageAccumulator:
    # ── class-level storage: survives multiple queue presses ────────────────
    # _states: key → dict with keys:
    #   buf           list of (1,H,W,C) tensors
    #   batch_target  int  – max_images value locked in at the start of the
    #                        current capture; 0 means no capture is active
    _states: dict = {}

    # ── ComfyUI node definition ──────────────────────────────────────────────
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "reset": (
                    "BOOLEAN",
                    {
                        "default":   False,
                        "label_on":  "Reset ON  (wipe buffer)",
                        "label_off": "Reset OFF (keep buffer)",
                    },
                ),
            },
            "optional": {
                "max_images": (
                    "INT",
                    {
                        "default": 0,
                        "min":     0,
                        "tooltip": "Capture batch size (reset=ON) or rolling-window cap (reset=OFF). 0 = unlimited.",
                    },
                ),
            },
            # ComfyUI injects the node's unique canvas ID here automatically.
            # This lets multiple accumulator nodes on the same canvas remain
            # completely independent of one another.
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES   = ("IMAGE", "INT")
    RETURN_NAMES   = ("images",  "count")
    OUTPUT_IS_LIST = (True,       False)
    FUNCTION       = "accumulate"
    CATEGORY       = "SimpleNodes"

    # ── internal helpers ─────────────────────────────────────────────────────
    @staticmethod
    def _cache_path(unique_id: str) -> str:
        """Return a safe filesystem path for this node's cache file."""
        os.makedirs(_CACHE_DIR, exist_ok=True)
        safe = "".join(
            c if (c.isalnum() or c in "-_") else "_"
            for c in str(unique_id)
        )
        return os.path.join(_CACHE_DIR, f"{safe}.pt")

    @classmethod
    def _load_from_disk(cls, unique_id: str) -> dict:
        """Try to restore state from disk. Always returns a valid state dict."""
        path = cls._cache_path(unique_id)
        if os.path.exists(path):
            try:
                data = torch.load(path, weights_only=True)
                if isinstance(data, dict) and "buf" in data:
                    state = {
                        "buf":          data.get("buf", []),
                        "batch_target": data.get("batch_target", 0),
                    }
                    print(
                        f"[SimpleImageAccumulator] Restored {len(state['buf'])} "
                        f"image(s) from disk for node {unique_id}."
                    )
                    return state
                elif isinstance(data, list):   # legacy plain-list format
                    print(
                        f"[SimpleImageAccumulator] Restored {len(data)} image(s) "
                        f"(legacy format) from disk for node {unique_id}."
                    )
                    return {"buf": data, "batch_target": 0}
            except Exception as exc:
                print(
                    f"[SimpleImageAccumulator] Could not load cache "
                    f"({path}): {exc}. Starting fresh."
                )
        return {"buf": [], "batch_target": 0}

    @classmethod
    def _save_to_disk(cls, unique_id: str, state: dict) -> None:
        """Persist the full state dict to disk (tensors + scalars)."""
        path = cls._cache_path(unique_id)
        try:
            torch.save(state, path)
        except Exception as exc:
            print(
                f"[SimpleImageAccumulator] Warning – could not persist "
                f"state to disk: {exc}"
            )

    @classmethod
    def _delete_cache(cls, unique_id: str) -> None:
        """Remove the cache file for this node (used on reset)."""
        path = cls._cache_path(unique_id)
        if os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass

    # ── main execution ───────────────────────────────────────────────────────
    @staticmethod
    def _append_images(buf: list, image: torch.Tensor, limit: int = 0) -> None:
        """Append frames from image tensor into buf, respecting an optional limit."""
        if image.dim() == 4:
            for i in range(image.shape[0]):
                if limit > 0 and len(buf) >= limit:
                    break
                buf.append(image[i].unsqueeze(0).clone())
        else:
            if limit == 0 or len(buf) < limit:
                buf.append(image.unsqueeze(0).clone())

    def accumulate(
        self,
        image:      torch.Tensor,
        reset:      bool = False,
        max_images: int  = 0,
        unique_id:  str  = "default",
    ):
        key = str(unique_id)
        cls = self.__class__

        # Step 1 – hydrate state from disk on the very first run after a restart
        if key not in cls._states:
            cls._states[key] = cls._load_from_disk(key)

        state        = cls._states[key]
        buf          = state["buf"]
        batch_target = state["batch_target"]   # 0 = no active capture

        # Step 2 – state machine
        if reset:
            if max_images > 0:
                # ── Capture mode ─────────────────────────────────────────────
                # Wipe when:
                #   • No capture is active yet  (batch_target == 0), OR
                #   • Previous batch is complete (len(buf) >= batch_target).
                # batch_target is locked in at wipe time, so changing
                # max_images mid-run (e.g. switching folders) is safe.
                batch_done = (batch_target > 0 and len(buf) >= batch_target)
                if batch_target == 0 or batch_done:
                    buf.clear()
                    batch_target = max_images
                    print(f"[SimpleImageAccumulator] Wipe – new capture "
                          f"(target={batch_target}) for node {key}.")

                self._append_images(buf, image, limit=batch_target)

                if len(buf) >= batch_target:
                    print(f"[SimpleImageAccumulator] Capture complete "
                          f"({len(buf)}/{batch_target}) for node {key}.")
            else:
                # max_images=0 with reset=ON: just accumulate everything,
                # no automatic wipe (user must toggle reset off then on).
                self._append_images(buf, image, limit=0)

        else:
            # ── Rolling-window mode ───────────────────────────────────────
            batch_target = 0   # clear capture state
            self._append_images(buf, image, limit=0)
            if max_images > 0 and len(buf) > max_images:
                del buf[: len(buf) - max_images]

        # Step 3 – persist state
        state["batch_target"] = batch_target
        cls._save_to_disk(key, state)

        # Step 4 – return clones so downstream mutations cannot corrupt cache
        out_images = [t.clone() for t in buf]
        count      = len(out_images)

        print(f"[SimpleImageAccumulator] node={key}  buffer={count}  "
              f"reset={reset}  batch_target={batch_target}")
        return (out_images, count)


# ---------------------------------------------------------------------------
# ComfyUI registration
# ---------------------------------------------------------------------------
NODE_CLASS_MAPPINGS        = {"SimpleImageAccumulator": SimpleImageAccumulator}
NODE_DISPLAY_NAME_MAPPINGS = {"SimpleImageAccumulator": "Simple Image Accumulator"}
