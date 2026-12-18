"""Group reward normalization for mixed ordinary and segmented episodes."""
import math


def post_process_rewards(args, samples):
    """Normalize once per rollout within each prompt, then broadcast to segments.

    Slime hook: --custom-reward-post-process-path
    rollout_environment.slime_rewards.post_process_rewards
    Generation and reward-model selection remain in Slime's existing lifecycle.
    """
    for sample in samples:
        if sample.remove_sample or sample.status == sample.Status.ABORTED:
            raise ValueError(
                "invalid_rollout_before_normalization: retry the original attempt or use "
                "--dynamic-sampling-filter-path rollout_environment.supervision.keep_trainable_group"
            )
    if getattr(args, "use_opd", False) and getattr(args, "opd_type", None) == "sglang":
        # Teacher probabilities are prepared by the sample hook, never extracted
        # from task reward. Refuse a partially supervised mixed batch.
        for sample in samples:
            if sample.teacher_log_probs is None or len(sample.teacher_log_probs) != sample.response_length:
                raise ValueError("sampled_opd_requires_aligned_teacher_targets_on_every_sample")
    raw = [sample.get_reward_value(args) for sample in samples]
    if any(not math.isfinite(r) for r in raw):
        raise ValueError("non_finite_rollout_reward")
    if not args.rewards_normalization or args.advantage_estimator not in {
        "grpo", "gspo", "cispo", "reinforce_plus_plus_baseline"
    }:
        return raw, raw

    groups, keys = {}, []
    for sample, reward in zip(samples, raw):
        rid = sample.rollout_id if sample.rollout_id is not None else sample.index
        if rid is None or sample.group_index is None:
            raise ValueError("mixed_reward_normalization_requires_group_index_and_rollout_id_or_index")
        key = (sample.group_index, rid)
        keys.append(key)
        rollouts = groups.setdefault(sample.group_index, {})
        if rid in rollouts and not math.isclose(rollouts[rid], reward, rel_tol=0, abs_tol=1e-7):
            raise ValueError("episode_segments_have_different_final_rewards")
        rollouts[rid] = reward

    normalized = {}
    use_std = args.advantage_estimator in {"grpo", "gspo", "cispo"} and args.grpo_std_normalization
    for group, rollouts in groups.items():
        values = list(rollouts.values())
        mean = math.fsum(values) / len(values)
        # Same sample standard deviation as Slime; one surviving rollout is zero.
        std = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.0
        scale = std + 1e-6 if use_std else 1.0
        for rid, reward in rollouts.items():
            normalized[group, rid] = (reward - mean) / scale
    return raw, [normalized[key] for key in keys]
