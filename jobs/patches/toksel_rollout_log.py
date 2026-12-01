"""TokSel-OPRD, logging only (no effect on training): accuracy of each step's training rollouts and a wandb table of
all of them."""

import numpy as np

CLIP_CHARS = 3000  # head and tail kept of each prompt and response in the table
COLUMNS = ["step", "prompt", "response", "ground_truth", "pred", "correct", "tokens"]


def clip(text: str, keep: int = CLIP_CHARS) -> str:
    if len(text) <= 2 * keep:
        return text
    return f"{text[:keep]}\n[... {len(text) - 2 * keep} chars ...]\n{text[-keep:]}"


def grade(response: str, ground_truth: str) -> tuple[str, bool]:
    """(extracted answer, correct) with the validation grader; a grader error counts as wrong."""
    from verl.utils.reward_score.ttrl_math import reward_func

    try:
        result = reward_func("rollout", response, ground_truth)
        return str(result.get("pred", "")), bool(result.get("acc", False))
    except Exception:
        return "", False


def toksel_rollout_log(tokenizer, batch, step: int) -> dict[str, float]:
    try:
        prompts = tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
        responses = tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
        gts = [str(rm["ground_truth"]) for rm in batch.non_tensor_batch["reward_model"]]
        response_len = batch.batch["responses"].shape[-1]
        tokens = batch.batch["attention_mask"][:, -response_len:].sum(-1).tolist()
        graded = [grade(r, g) for r, g in zip(responses, gts, strict=True)]
        metrics = {
            "rollout/acc": float(np.mean([correct for _, correct in graded])),
            "rollout/has_boxed": float(np.mean([bool(pred) for pred, _ in graded])),
        }
        import wandb

        if wandb.run is not None:
            rows = [
                [step, clip(p), clip(r), g, pred, correct, int(t)]
                for p, r, g, (pred, correct), t in zip(prompts, responses, gts, graded, tokens, strict=True)
            ]
            # Committed together with the trainer's own metrics for this step.
            wandb.log({"rollout/samples": wandb.Table(columns=COLUMNS, data=rows)}, step=step, commit=False)
        return metrics
    except Exception as e:
        print(f"[toksel_rollout_log] skipped step {step}: {e!r}", flush=True)
        return {}
