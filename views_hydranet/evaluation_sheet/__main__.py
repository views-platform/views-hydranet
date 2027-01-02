"""Draw the evaluation sheets of one start month: one picture per violence type.

python -m views_hydranet.evaluation_sheet <predictions folder> <recorded parquet> <out dir>
    --what body|forecast [--origin i]
"""

import argparse

from views_hydranet.evaluation_sheet.saved_run import TARGETS, read_saved_values


def main(argv=None):
    from views_hydranet.evaluation_sheet.drawing import KINDS, save_sheet

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="the predictions_<run type>_<time> folder of a run")
    parser.add_argument("recorded", help="parquet file of recorded deaths")
    parser.add_argument("out_dir", help="where the pictures are written")
    parser.add_argument("--origin", type=int, default=0, help="which start month (0 = first)")
    parser.add_argument(
        "--what", required=True, choices=KINDS,
        help="what the saved lr_ values of this run are: the body alone, or the full forecast. "
        "The files do not say which, so it has to be stated.",
    )  # fmt: skip
    args = parser.parse_args(argv)
    written = []
    for target in TARGETS:
        saved = read_saved_values(args.predictions, args.recorded, args.origin, target)
        written.append(save_sheet(saved, args.origin, args.what, args.out_dir))
        print(written[-1])
    return written


if __name__ == "__main__":
    main()
