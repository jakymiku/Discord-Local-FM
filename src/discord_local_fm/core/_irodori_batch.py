"""Run directly in the Irodori environment, with one runtime per job."""

import argparse
import json
import sys
from pathlib import Path


def join_pcm_chunks(chunks, sample_rate, pause_sec, peak_limit=0.89125):
    """Join channel-first tensors and attenuate the whole clip uniformly."""
    import torch

    gap = chunks[0].new_zeros((chunks[0].shape[0], round(sample_rate * pause_sec)))
    parts = []
    for chunk in chunks:
        if parts:
            parts.append(gap)
        parts.append(chunk)
    joined = torch.cat(parts, dim=-1)
    peak = joined.abs().max().item()
    if peak > peak_limit:
        joined.mul_(peak_limit / peak)
    return joined


def render(job):
    from irodori_tts.inference_runtime import (
        InferenceRuntime,
        RuntimeKey,
        SamplingRequest,
        default_runtime_device,
        download_hf_checkpoint,
        save_wav,
    )

    checkpoint = job.get("checkpoint_path") or download_hf_checkpoint(job["hf_checkpoint"])
    device = default_runtime_device()
    key = RuntimeKey(checkpoint=str(checkpoint), model_device=device, codec_device=device)
    options = {
        name: job[name]
        for name in ("style_caption", "ref_wav", "voice_caption", "num_steps", "cfg_scale_speaker")
        if job.get(name) is not None
    }
    runtime = InferenceRuntime.from_key(key)
    try:
        for clip in job.get("clips", [job]):
            chunks = []
            rate = None
            for sentence in clip["sentences"]:
                result = runtime.synthesize(SamplingRequest(text=sentence, **options), log_fn=None)
                if rate is not None and rate != result.sample_rate:
                    raise ValueError("Inconsistent sentence sample rates")
                rate = result.sample_rate
                chunks.append(result.audio.detach().cpu())
            audio = join_pcm_chunks(chunks, rate, job["pause_sec"], job["peak_limit"])
            save_wav(clip["output_wav"], audio, rate)
    finally:
        runtime.unload()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True)
    payload = json.loads(parser.parse_args().job.read_text(encoding="utf-8"))
    sys.path.insert(0, payload["irodori_dir"])
    render(payload)
