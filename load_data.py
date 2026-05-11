import argparse

import torch


parser = argparse.ArgumentParser(description="Inspect extracted reference embeddings")
parser.add_argument(
    "path",
    nargs="?",
    default="/ewsc/ewsc/repu/reference_embeddings_vit_dino_3000.pt",
    help="Path to a reference embeddings .pt file.",
)
parser.add_argument(
    "--layer",
    default=None,
    help="Optional layer name to inspect, for example l10.",
)
parser.add_argument(
    "--sample-index",
    type=int,
    default=None,
    help="Optional sample index to print embeddings for.",
)
parser.add_argument(
    "--max-values",
    type=int,
    default=10,
    help="Maximum embedding values to print when --sample-index is used.",
)


def summarize_tensor(name, tensor):
    print(f"{name}: shape={tuple(tensor.shape)}, dtype={tensor.dtype}")


def main():
    args = parser.parse_args()
    payload = torch.load(args.path, map_location="cpu")

    metadata = payload.get("metadata", {})
    layer_embeddings = payload["layer_embeddings"]
    final_embeddings = payload["final_embeddings"]
    sample_ids = payload.get("sample_ids", [])

    print(f"Loaded: {args.path}")
    print("\nMetadata:")
    for key, value in metadata.items():
        print(f"  {key}: {value}")

    print(f"\nNumber of samples: {final_embeddings.shape[0]}")
    if sample_ids:
        print(f"First sample id: {sample_ids[0]}")
        print(f"Last sample id: {sample_ids[-1]}")

    print("\nLayer embeddings:")
    for layer_name, embeddings in layer_embeddings.items():
        summarize_tensor(f"  {layer_name}", embeddings)
    summarize_tensor("\nFinal embeddings", final_embeddings)

    if args.layer is not None:
        if args.layer not in layer_embeddings:
            available = ", ".join(layer_embeddings.keys())
            raise ValueError(f"Layer '{args.layer}' not found. Available layers: {available}")
        summarize_tensor(f"\nSelected layer {args.layer}", layer_embeddings[args.layer])

    if args.sample_index is not None:
        if args.sample_index < 0 or args.sample_index >= final_embeddings.shape[0]:
            raise IndexError(f"--sample-index must be in [0, {final_embeddings.shape[0] - 1}]")

        idx = args.sample_index
        print(f"\nSample {idx}:")
        if sample_ids:
            print(f"  id: {sample_ids[idx]}")

        if args.layer is not None:
            selected = layer_embeddings[args.layer][idx]
            values = selected.flatten()[: args.max_values].tolist()
            print(f"  {args.layer} first {len(values)} values: {values}")

        selected = final_embeddings[idx]
        values = selected.flatten()[: args.max_values].tolist()
        print(f"  final first {len(values)} values: {values}")


if __name__ == "__main__":
    main()