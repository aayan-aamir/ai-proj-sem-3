"""Create a separate H.264 copy for Windows, preserving the original."""
import argparse
import shutil
import subprocess
from pathlib import Path
import tempfile


def convert(source):
    source = Path(source).resolve(strict=True)
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        exe = get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("Install the encoder with python -m pip install imageio-ffmpeg")
    dest = source.with_name(source.stem + "_H264.mp4")
    with tempfile.TemporaryDirectory(dir=source.parent) as temp:
        target = Path(temp) / "video.mp4"
        common = [exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror"]
        subprocess.run(common + ["-i", str(source), "-map", "0:v:0", "-an", "-c:v", "libx264",
                                "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                                "-movflags", "+faststart", str(target)], check=True)
        subprocess.run(common + ["-i", str(target), "-map", "0:v:0", "-f", "null", "-"], check=True)
        target.replace(dest)
    print("Verified H.264 playback copy:", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    convert(parser.parse_args().video)
