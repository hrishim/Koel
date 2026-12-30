import sys
import json
import click
import httpx

BASE_URL_DEFAULT = "http://localhost:8880"


def get_base_url(ctx) -> str:
    return ctx.obj.get("base_url", BASE_URL_DEFAULT)


@click.group()
@click.option("--host", default=BASE_URL_DEFAULT, envvar="KOEL_URL", show_default=True,
              help="Koel server URL")
@click.pass_context
def cli(ctx, host):
    ctx.ensure_object(dict)
    ctx.obj["base_url"] = host.rstrip("/")


@cli.command()
@click.pass_context
def status(ctx):
    """Check if the Koel server is running."""
    try:
        r = httpx.get(f"{get_base_url(ctx)}/health", timeout=3)
        if r.status_code == 200:
            click.echo("Server is running.")
        else:
            click.echo(f"Server returned status {r.status_code}.", err=True)
            sys.exit(1)
    except httpx.ConnectError:
        click.echo("Server is not running.", err=True)
        sys.exit(1)


@cli.command()
@click.pass_context
def models(ctx):
    """List available models and their load status."""
    try:
        r = httpx.get(f"{get_base_url(ctx)}/models", timeout=5)
        r.raise_for_status()
    except httpx.ConnectError:
        click.echo("Server is not running.", err=True)
        sys.exit(1)
    for m in r.json():
        loaded = "loaded" if m.get("loaded") else "not loaded"
        speakers = m.get("speakers")
        speaker_info = f"  speakers: {', '.join(speakers)}" if speakers else ""
        langs = m.get("languages")
        lang_info = f"  languages: {', '.join(langs)}" if langs else ""
        features = m.get("features", [])
        feature_info = f"  features: {', '.join(features)}" if features else ""
        click.echo(f"  {m['name']:20s}  [{loaded}]{speaker_info}{lang_info}{feature_info}")


@cli.command()
@click.option("--model", "-m", required=True, help="Model name (e.g. indic-parler, veena)")
@click.option("--speaker", "-s", default=None, help="Speaker/voice name")
@click.option("--language", "-l", default=None, help="Language code")
@click.option("--out", "-o", default=None, help="Output file path (WAV or MP3). Plays audio if omitted.")
@click.option("--format", "fmt", default="wav", type=click.Choice(["wav", "mp3"]), show_default=True)
@click.option("--option", "-O", multiple=True, metavar="KEY=VALUE",
              help="Model-specific option, e.g. -O caption='A calm speaker'")
@click.option("--timeout", default=300, show_default=True,
              help="HTTP timeout in seconds (increase for long/chunked requests)")
@click.argument("text")
@click.pass_context
def speak(ctx, model, speaker, language, out, fmt, option, timeout, text):
    """Synthesize TEXT and save to file or play audio."""
    options = {}
    for opt in option:
        if "=" not in opt:
            click.echo(f"Invalid option format: {opt!r}. Use KEY=VALUE.", err=True)
            sys.exit(1)
        k, v = opt.split("=", 1)
        options[k.strip()] = v.strip()

    payload: dict = {"model": model, "text": text, "output_format": fmt, "options": options}
    if speaker:
        payload["speaker"] = speaker
    if language:
        payload["language"] = language

    try:
        r = httpx.post(f"{get_base_url(ctx)}/synthesize", json=payload, timeout=timeout)
    except httpx.ConnectError:
        click.echo("Server is not running.", err=True)
        sys.exit(1)

    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        click.echo(f"Error: {detail}", err=True)
        sys.exit(1)

    if out:
        with open(out, "wb") as f:
            f.write(r.content)
        click.echo(f"Saved to {out}")
    else:
        _play_audio(r.content, fmt)


@cli.command()
@click.argument("name")
@click.pass_context
def load(ctx, name):
    """Load a model into memory."""
    try:
        r = httpx.post(f"{get_base_url(ctx)}/models/{name}/load", timeout=300)
        r.raise_for_status()
        click.echo(r.json().get("status", "done"))
    except httpx.ConnectError:
        click.echo("Server is not running.", err=True)
        sys.exit(1)
    except httpx.HTTPStatusError as e:
        try:
            detail = e.response.json().get("detail", e.response.text)
        except Exception:
            detail = e.response.text
        click.echo(f"Error: {detail}", err=True)
        sys.exit(1)


@cli.command()
@click.argument("name")
@click.pass_context
def unload(ctx, name):
    """Unload a model from memory."""
    try:
        r = httpx.post(f"{get_base_url(ctx)}/models/{name}/unload", timeout=30)
        r.raise_for_status()
        click.echo(r.json().get("status", "done"))
    except httpx.ConnectError:
        click.echo("Server is not running.", err=True)
        sys.exit(1)


# HuggingFace repo for each known model
_HF_REPOS: dict[str, dict] = {
    "indic-parler": {
        "repo_id": "ai4bharat/indic-parler-tts",
        "ignore_patterns": ["*.msgpack", "*.h5", "flax_model*", "*.ot"],
    },
    "veena": {
        "repo_id": "maya-research/Veena",
        "ignore_patterns": [],
    },
    "qwen3-tts": {
        "repo_id": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "ignore_patterns": [],
    },
    "chatterbox-turbo": {
        "repo_id": "ResembleAI/chatterbox-turbo",
        "allow_patterns": ["*.safetensors", "*.json", "*.txt", "*.pt", "*.model"],
    },
    "chatterbox": {
        "repo_id": "ResembleAI/chatterbox",
        "allow_patterns": ["ve.safetensors", "t3_cfg.safetensors", "s3gen.safetensors", "tokenizer.json", "conds.pt"],
    },
    "chatterbox-multilingual": {
        "repo_id": "ResembleAI/chatterbox",
        "allow_patterns": ["ve.pt", "t3_mtl23ls_v2.safetensors", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json"],
    },
    "f5-tts": {
        "repo_id": "SWivid/F5-TTS",
        "allow_patterns": ["F5TTS_v1_Base/*"],
    },
    "f5-tts-indic-en": {
        "repo_id": "hrishim/f5-tts-indic-en",
        "allow_patterns": ["model_80000.safetensors", "vocab.txt"],
    },
    "f5-tts-indic-en-137k": {
        "repo_id": "hrishim/f5-tts-indic-en",
        "allow_patterns": ["model_137200.safetensors", "vocab.txt"],
    },
}


@cli.command()
@click.argument("model", metavar="MODEL")
@click.option("--dir", "models_dir", default=None, envvar="KOEL_MODELS_DIR",
              help="Directory to save model weights (default: ~/.koel/models)")
def pull(model, models_dir):
    """Download MODEL weights from HuggingFace.

    MODEL must be one of: indic-parler, veena, qwen3-tts, chatterbox-turbo,
    chatterbox, chatterbox-multilingual, f5-tts,
    f5-tts-indic-en, f5-tts-indic-en-137k
    """
    from pathlib import Path
    from huggingface_hub import snapshot_download

    if model not in _HF_REPOS:
        click.echo(f"Unknown model '{model}'. Available: {', '.join(_HF_REPOS)}", err=True)
        sys.exit(1)

    cfg = _HF_REPOS[model]
    dest = Path(models_dir) / model if models_dir else Path.home() / ".koel" / "models" / model
    dest.mkdir(parents=True, exist_ok=True)

    click.echo(f"Downloading {cfg['repo_id']} → {dest}")
    snapshot_download(
        repo_id=cfg["repo_id"],
        local_dir=str(dest),
        ignore_patterns=cfg.get("ignore_patterns") or None,
        allow_patterns=cfg.get("allow_patterns") or None,
    )
    click.echo(f"Done. Saved to {dest}")


def _play_audio(audio_bytes: bytes, fmt: str) -> None:
    """Play audio bytes using system tools."""
    import tempfile, subprocess, os
    suffix = ".mp3" if fmt == "mp3" else ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(audio_bytes)
        tmp_path = f.name
    try:
        # Try aplay (Linux), then afplay (macOS), then ffplay
        for player in (["aplay", tmp_path], ["afplay", tmp_path], ["ffplay", "-nodisp", "-autoexit", tmp_path]):
            try:
                subprocess.run(player, check=True, capture_output=True)
                return
            except (FileNotFoundError, subprocess.CalledProcessError):
                continue
        click.echo("Could not find a player (aplay/afplay/ffplay). Save with --out instead.", err=True)
    finally:
        os.unlink(tmp_path)


if __name__ == "__main__":
    cli()
