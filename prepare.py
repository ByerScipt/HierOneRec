import argparse
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["clean", "embed", "index", "sft", "rl"])
    args = parser.parse_args(sys.argv[1:2])
    options = sys.argv[2:]
    if args.stage == "clean":
        from data.dataset import clean_main as prepare
    elif args.stage == "embed":
        from data.index import embed_main as prepare
    elif args.stage == "index":
        from data.index import index_main as prepare
    elif args.stage == "sft":
        from data.dataset import prepare_sft as prepare
    else:
        from data.rl import prepare_rl as prepare
    prepare(options)


if __name__ == "__main__":
    main()
