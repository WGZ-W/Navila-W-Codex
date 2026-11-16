"""Checkpoint-compatible configuration for per-frame history token pooling."""


def history_grid_sizes(config, requested=None):
    image_size = getattr(config, "history_image_size", 384)
    patch_size = getattr(config, "history_patch_size", 32)
    if (
        type(patch_size) is not int
        or type(image_size) is not int
        or patch_size <= 0
        or image_size <= 0
        or image_size % patch_size
    ):
        raise ValueError("History image size must be positive and divisible by its patch size")
    input_grid = image_size // patch_size
    setting = getattr(config, "history_output_grid_size", 0) if requested is None else requested
    if setting is None:
        setting = 0
    if type(setting) is not int or not 0 <= setting <= input_grid:
        raise ValueError(f"history_output_grid_size must be an integer from 0 (disabled) to {input_grid}")
    return input_grid, setting or input_grid


def configure_history_pooling(config, requested=None, resuming=False):
    input_grid, saved_grid = history_grid_sizes(config)
    _, output_grid = history_grid_sizes(config, requested)
    if resuming and output_grid != saved_grid:
        raise ValueError(
            "Cannot change history_output_grid_size while restoring an optimizer. "
            "Use the saved checkpoint as MODEL_PATH and a new OUTPUT_DIR for a pooling experiment."
        )
    config.history_output_grid_size = 0 if output_grid == input_grid else output_grid
