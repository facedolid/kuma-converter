#!/usr/bin/env python3
"""Convert a Kuma source to readable C++23; no network or submission."""
from pathlib import Path
import argparse
import sys
from kuma.compiler import transpile
from kuma.model import KumaError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("auto", "cpp", "mixed"))
    parser.add_argument("--compile-commands", type=Path)
    parser.add_argument("--headers", type=Path, help="v2 の公開 include ディレクトリ")
    parser.add_argument("--acl", type=Path, help="固定 ACL の atcoder ディレクトリの親")
    args = parser.parse_args()
    if (args.headers is None) != (args.acl is None):
        parser.error("--headers と --acl は両方指定してください")
    if args.headers is not None and (args.mode or args.compile_commands):
        parser.error("v2 に --mode や --compile-commands は指定できません")
    if args.source.resolve() == args.output.resolve():
        parser.error("入力ファイルと出力ファイルは別にしてください")
    source = ""
    try:
        with args.source.open(encoding="utf-8", newline="") as stream:
            source = stream.read()
        if args.headers is not None:
            from kuma.v2_assembly import assemble_body
            result = assemble_body(source, args.headers.absolute(), args.acl.absolute(),
                                   directory=args.source.absolute().parent).decode("utf-8")
        else:
            result = transpile(source, str(args.source), mode=args.mode or "auto",
                               compile_commands=args.compile_commands, compact=True,
                               probe_native=args.mode is not None)
        with args.output.open("x", encoding="utf-8", newline="") as stream:
            stream.write(result)
    except KumaError as error:
        print(error.format(args.source.name, source), file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print(f"変換できません: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
