"""Explicit bounds for the CPU-only OpenFly TFDS input pipeline."""

import os
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RLDSPipelineConfig:
    read_cycle_length: int = 1
    read_block_length: int = 1
    read_parallel_calls: int = 1
    decode_parallel_calls: int = 1
    cycle_length: int = 2
    parallel_calls: int = 1
    prefetch: int = 1
    threadpool_size: int = 4

    @classmethod
    def from_env(cls):
        values = {}
        for field, default in asdict(cls()).items():
            variable = f"OPENFLY_RLDS_{field.upper()}"
            minimum = 0 if field == "prefetch" else 1
            try:
                value = int(os.environ.get(variable, str(default)))
            except ValueError as error:
                raise ValueError(f"{variable} must be an integer >= {minimum}") from error
            if value < minimum:
                raise ValueError(f"{variable} must be an integer >= {minimum}; AUTOTUNE is not supported here")
            values[field] = value
        config = cls(**values)
        if config.read_parallel_calls > config.read_cycle_length:
            raise ValueError("OPENFLY_RLDS_READ_PARALLEL_CALLS must not exceed OPENFLY_RLDS_READ_CYCLE_LENGTH")
        if config.parallel_calls > config.cycle_length:
            raise ValueError("OPENFLY_RLDS_PARALLEL_CALLS must not exceed OPENFLY_RLDS_CYCLE_LENGTH")
        return config

    def options(self, tf):
        options = tf.data.Options()
        options.autotune.enabled = False
        options.experimental_optimization.inject_prefetch = False
        options.experimental_optimization.map_parallelization = False
        options.threading.private_threadpool_size = self.threadpool_size
        options.threading.max_intra_op_parallelism = 1
        return options

    def read_config(self, tf, tfds, seed):
        return tfds.ReadConfig(
            shuffle_seed=seed,
            options=self.options(tf),
            skip_prefetch=True,
            try_autocache=False,
            interleave_cycle_length=self.read_cycle_length,
            interleave_block_length=self.read_block_length,
            num_parallel_calls_for_interleave_files=self.read_parallel_calls,
            num_parallel_calls_for_decode=self.decode_parallel_calls,
            override_buffer_size=8 * 1024 * 1024,
        )
