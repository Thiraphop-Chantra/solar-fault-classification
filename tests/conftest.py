"""Pin the math libraries' thread pools before numpy loads, exactly as every `solar-fault` command
does, so tests see the same bit-for-bit numerics as the pipeline."""

from solar_fault_classification.runtime import pin_math_threads

pin_math_threads()
