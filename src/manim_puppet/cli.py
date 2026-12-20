"""``manim-puppet`` command line.

    manim-puppet inspect character.svg
    manim-puppet lipsync voice.mp3 -o voice.visemes.json
    manim-puppet record -o take1.json            # webcam 0
    manim-puppet record --video me.mp4 -o take1.json
    manim-puppet import Character.puppet -o character/   # from Character Animator
    manim-puppet take "take 1.arf" -o take1.json         # a Character Animator take
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _inspect(args):
    from .puppet import Puppet

    print(Puppet(args.puppet).describe())


def _lipsync(args):
    from .lipsync import lipsync

    track = lipsync(args.audio, engine=args.engine,
                    **({"dialog": open(args.dialog).read()} if args.dialog else {}))
    out = args.output or args.audio + ".visemes.json"
    track.save(out)
    print(f"{track} ({track.meta.get('engine')}) -> {out}")
    if args.print:
        for t, v in track.keys:
            print(f"{t:8.3f}  {v}")


def _record(args):
    from .mocap import record

    source = args.video if args.video else args.camera
    track = record(source, args.output, preview=not args.no_preview, mirror=not args.no_mirror,
                   calibrate=args.calibrate, duration=args.duration, smooth=args.smooth)
    print(f"{track} -> {args.output}")


def _import(args):
    from .ch_import import import_puppet
    from .puppet import Puppet

    out = args.output or Path(args.puppet).stem
    summary = import_puppet(args.puppet, out, height=args.height, takes=not args.no_takes)
    print(f"artwork  -> {Path(out) / summary['artwork']}")
    print(f"puppet   -> {Path(out) / summary['puppet']}")
    for t in summary["takes"]:
        print(f"take     -> {Path(out) / t}")
    for side, joints in summary["handles"].items():
        print(f"inferred {side.lower()} arm handles: {', '.join(joints)}")
    if args.outline:
        print("\n".join(summary["outline"]))
    print()
    print(Puppet(Path(out) / summary["puppet"]).describe())


def _take(args):
    from .ch_take import take_to_motion

    track = take_to_motion(args.take, fps=args.fps, mirror=args.mirror)
    out = args.output or str(Path(args.take).with_suffix(".motion.json"))
    track.save(out)
    print(f"{track} -> {out}")


def _studio(args):
    from .studio import Studio, serve

    camera = None if args.no_camera else (args.video or args.camera)
    studio = Studio(args.puppet, camera=camera, microphone=not args.no_mic,
                    takes=args.takes, size=args.size)
    studio.start()
    try:
        serve(studio, port=args.port, open_browser=not args.no_browser)
    finally:
        studio.close()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="manim-puppet", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("inspect", help="show what the puppet rig recognised in the artwork")
    p.add_argument("puppet", help=".svg or .toml puppet file")
    p.set_defaults(fn=_inspect)

    p = sub.add_parser("lipsync", help="analyse an audio file into visemes")
    p.add_argument("audio")
    p.add_argument("-o", "--output")
    p.add_argument("--engine", choices=["auto", "builtin", "rhubarb"], default="auto")
    p.add_argument("--dialog", help="transcript text file (rhubarb only)")
    p.add_argument("--print", action="store_true", help="print the keys")
    p.set_defaults(fn=_lipsync)

    p = sub.add_parser("record", help="record face motion capture to a take file")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--video", help="track a video file instead of the webcam")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--no-mirror", action="store_true")
    p.add_argument("--calibrate", type=float, default=1.0, help="neutral-face seconds")
    p.add_argument("--duration", type=float, help="stop after N recorded seconds")
    p.add_argument("--smooth", type=float, default=0.06, help="smoothing window, seconds")
    p.set_defaults(fn=_record)

    p = sub.add_parser("import", help="convert an Adobe Character Animator .puppet")
    p.add_argument("puppet", help=".puppet file")
    p.add_argument("-o", "--output", help="output folder (default: the puppet's name)")
    p.add_argument("--height", type=float, default=7.0, help="puppet height in scene units")
    p.add_argument("--no-takes", action="store_true", help="don't convert recorded takes")
    p.add_argument("--outline", action="store_true", help="print the layer outline")
    p.set_defaults(fn=_import)

    p = sub.add_parser("take", help="convert a Character Animator take (.arf) to a motion track")
    p.add_argument("take")
    p.add_argument("-o", "--output")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--mirror", action="store_true", help="swap screen left and right")
    p.set_defaults(fn=_take)

    p = sub.add_parser("studio", help="open the recording studio (live puppet preview in a browser)")
    p.add_argument("puppet", help=".svg or .toml puppet file")
    p.add_argument("--camera", type=int, default=0, help="webcam index")
    p.add_argument("--video", help="use a video file (and its sound) instead of webcam and mic")
    p.add_argument("--no-camera", action="store_true")
    p.add_argument("--no-mic", action="store_true")
    p.add_argument("--takes", help="folder for takes (default: <puppet folder>/takes)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--size", type=int, default=720, help="preview size in pixels")
    p.add_argument("--no-browser", action="store_true", help="don't open a browser")
    p.set_defaults(fn=_studio)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
