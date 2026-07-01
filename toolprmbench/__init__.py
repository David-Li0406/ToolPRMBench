"""ToolPRMBench: evaluating process reward models for tool-using agents.

The public surface intentionally stays small. Most users interact with the
package through the command line::

    python -m toolprmbench.evaluate --evaluator <name> --model <id> --dataset <name>

See ``toolprmbench.evaluators`` for the available evaluators and
``toolprmbench.core`` for the shared building blocks.
"""

__version__ = "0.1.0"

DATASETS = ["GTA", "tooltalk", "bfcl", "ToolSandbox"]
