"""CPU model files for the golden workflow."""

from rig_stand_in import stage_sandbox_character_models
from test_generate_stand_in import PLACEHOLDER_MODELS

SYNTHETIC_MODELS = PLACEHOLDER_MODELS + [
    "anima/adapters/anima_ref_adapter_v2_r64.safetensors",
    "anima/adapters/snapref_v3_fp8.safetensors",
    "anima/adapters/mvpaint.safetensors",
]


def stage_golden_models(models_dir, data_dir, files=(), dirs=()):
    model_root = models_dir.resolve()

    def fixture_path(rel):
        path = (model_root / rel).resolve()
        if not path.is_relative_to(model_root):
            raise ValueError(f"Recorded model path escapes the sandbox: {rel}")
        return path

    for rel in {*SYNTHETIC_MODELS, *files}:
        path = fixture_path(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(b"CPU golden worker fixture")
    for rel in dirs:
        fixture_path(rel).mkdir(parents=True, exist_ok=True)
    stage_sandbox_character_models(
        data_dir, models_dir, "anima", "anima_adapters", "anima_ref", "anima_mvpaint",
        "anima_vace_depth", "hy3d_shape", "skintokens",
    )
