import argparse


def whole_number(text):
    """A count of steps, checkpoints, repeats or workers below 1 makes no run.
    Without the limit:
      * run_scenario.py takes --every 0 for no option. Other counts below 1
        make scenarios.evolve raise ValueError or run no step.
      * profile_scenario.py --steps 0 divides by zero, and --steps -2 prints
        -0.0 ms.
      * time_scenario.py --repeats 0 prints empty lists, and the min() of
        benchmark.py raises on them.
      * run_literature_checks.py -j 0 stops with a traceback."""
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not 1 or more")
    return n
