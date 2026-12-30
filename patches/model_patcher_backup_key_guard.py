"""Guard ModelPatcher backup restoration against stale torch.compile _orig_mod keys.

When torch.compile replaces a submodule with an OptimizedModule (e.g. per-block
torch.compile wrappers that swap modules during apply_model), Module.named_modules()
or state_dict() walks through the wrapper's `_orig_mod` attribute. If ModelPatcherDynamic
registers `self.backup` keys while that wrapper is active, keys such as
`diffusion_model.layers.0._orig_mod.feed_forward.w1.weight` are recorded.

At unload time outside apply_model, the module is the plain block again, so resolving
the recorded `_orig_mod` path raises AttributeError in restore_loaded_backups().

This patch does not touch torch.compile wrappers, patching, or LoRA baking. It only
repairs `self.backup` keys that no longer resolve on the current model tree, mapping
them to the equivalent non-wrapped attribute path (which resolves to the exact same
parameter/buffer object) before the stock restoration runs.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_FLAG = "_hswq_backup_key_guard_installed"


def _normalize_backup_keys(model, backup) -> int:
    if not isinstance(backup, dict) or not backup:
        return 0
    import comfy.utils

    changed = 0
    for key in list(backup.keys()):
        if "_orig_mod" not in key or key not in backup:
            continue
        try:
            comfy.utils.resolve_attr(model, key)
            continue
        except AttributeError:
            pass

        cand = key
        while "._orig_mod." in cand or cand.endswith("._orig_mod"):
            cand = cand.replace("._orig_mod.", ".")
            if cand.endswith("._orig_mod"):
                cand = cand[: -len("._orig_mod")]
        if cand == key:
            continue
        try:
            comfy.utils.resolve_attr(model, cand)
        except AttributeError:
            continue

        entry = backup.pop(key)
        if cand not in backup:
            backup[cand] = entry
        changed += 1
    return changed


def install_model_patcher_backup_key_guard() -> bool:
    try:
        import comfy.model_patcher as mp
    except ImportError:
        return False

    Dynamic = getattr(mp, "ModelPatcherDynamic", None)
    if Dynamic is None:
        return False

    original_restore = getattr(Dynamic, "restore_loaded_backups", None)
    if original_restore is None:
        return False
    if getattr(original_restore, _FLAG, False):
        return True

    def restore_loaded_backups(self):
        try:
            n = _normalize_backup_keys(self.model, getattr(self, "backup", None))
            if n > 0:
                logger.info("[HSWQ BackupKeyGuard] normalized %d stale _orig_mod backup keys before restore", n)
        except Exception as exc:
            logger.warning("[HSWQ BackupKeyGuard] backup key normalization skipped: %s", exc)
        return original_restore(self)

    setattr(restore_loaded_backups, _FLAG, True)
    restore_loaded_backups._hswq_orig = original_restore
    Dynamic.restore_loaded_backups = restore_loaded_backups

    # Base ModelPatcher.unpatch_model (non-dynamic branch) also restores self.backup.
    Base = getattr(mp, "ModelPatcher", None)
    original_unpatch = getattr(Base, "unpatch_model", None) if Base is not None else None
    if original_unpatch is not None and not getattr(original_unpatch, _FLAG, False):
        def unpatch_model(self, device_to=None, unpatch_weights=True):
            if unpatch_weights:
                try:
                    _normalize_backup_keys(self.model, getattr(self, "backup", None))
                except Exception as exc:
                    logger.warning("[HSWQ BackupKeyGuard] backup key normalization skipped: %s", exc)
            return original_unpatch(self, device_to=device_to, unpatch_weights=unpatch_weights)

        setattr(unpatch_model, _FLAG, True)
        unpatch_model._hswq_orig = original_unpatch
        Base.unpatch_model = unpatch_model

    logger.info("[HSWQ BackupKeyGuard] installed (backup _orig_mod key normalization before restore)")
    return True
