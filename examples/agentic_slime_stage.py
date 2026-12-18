"""Call in the slime rollout actor after synchronizing weights, before queries.

The caller supplies mixed slime Samples with explicit rollout_mode metadata,
and the actual sampling parameters for this batch (including its seed).
Configure custom_generate_function_path=rollout_environment.slime.generate.
No data is enabled here.
"""
import asyncio

from rollout_environment.agentic_slime import prepare_agentic_samples
from slime.rollout.sglang_rollout import generate_and_rm


async def rollout_batch(args,samples,sampling_params,*,weight_version,evaluation=False):
    if args.custom_generate_function_path != 'rollout_environment.slime.generate':
        raise ValueError('configure_rollout_environment_dispatcher')
    # weight_version must change at every weight synchronization, including resume.
    args.rollout_environment_run_version=weight_version
    await prepare_agentic_samples(args,samples,sampling_params,evaluation=evaluation)
    # Existing EpisodeRunner limits and slime's real SGLang output IDs are reused.
    # Keep Slime's hooks and ordinary RM; each task owns its mutable token budget.
    # Results may be ordinary Samples, episode segment lists, or excluded Samples.
    return await asyncio.gather(*(generate_and_rm(args,s,sampling_params.copy(),evaluation=evaluation) for s in samples))
