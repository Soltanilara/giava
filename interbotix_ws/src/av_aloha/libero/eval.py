"""lerobot-eval with the import order that does not segfault.

`lerobot-eval` imports lerobot.configs before lerobot.policies.factory and
dies with SIGSEGV on this machine (same crash as rollout_policy.py had).
Importing the factory first fixes it.  Every argument passes straight
through, so the lerobot docs' commands work with `python eval.py` in place
of `lerobot-eval`:

    MUJOCO_GL=egl python eval.py --policy.path=HuggingFaceVLA/smolvla_libero \\
        --env.type=libero --env.task=libero_10 --env.task_ids='[0]' \\
        --eval.batch_size=1 --eval.n_episodes=10 --output_dir=runs/x
"""

import lerobot.policies.factory  # noqa: F401  -- must come first

from lerobot.scripts.lerobot_eval import main

if __name__ == "__main__":
    main()
