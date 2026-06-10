import argparse
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reference scaler for raw binary row-major matrices."
    )

    parser.add_argument("--input", required=True, help="Input raw binary file")
    parser.add_argument("--output", required=True, help="Output raw binary file")
    parser.add_argument("--samples", type=int, required=True, help="Number of rows N")
    parser.add_argument("--features", type=int, required=True, help="Number of columns D")
    parser.add_argument(
        "--mode",
        choices=["standard", "minmax"],
        required=True,
        help="Scaling mode",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float64"],
        default="float64",
        help="Input/output dtype",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    dtype = np.float32 if args.dtype == "float32" else np.float64

    x = np.fromfile(args.input, dtype=dtype)
    expected_values = args.samples * args.features
    if x.size != expected_values:
        raise ValueError(
            f"Expected {expected_values} values, found {x.size}. "
            "Check N, D, and the input file."
        )

    x = x.reshape(args.samples, args.features)

    if args.mode == "standard":
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std = np.where(std == 0, 1.0, std)
        y = (x - mean) / std
    else:
        min_val = x.min(axis=0)
        max_val = x.max(axis=0)
        denom = max_val - min_val
        denom = np.where(denom == 0, 1.0, denom)
        y = (x - min_val) / denom

    y.astype(dtype, copy=False).tofile(args.output)

    print("Reference scaling completed successfully.")
    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")
    print(f"Shape:  ({args.samples}, {args.features})")
    print(f"Mode:   {args.mode}")
    print(f"Dtype:  {args.dtype}")


if __name__ == "__main__":
    main()
