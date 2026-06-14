#!/usr/bin/env python3
"""Dry-run the v2 -> v3 warm-start tensor matching WITHOUT training or GPU.

Replicates exactly what the patched distiller load_checkpoint (lean/partial path)
does at warm-start time: keep only source (v2) tensors whose key name AND shape
match the target (v3) model, leave everything else at the target's init.

We use a real v3 checkpoint (e.g. the dry-run init) as a stand-in for the v3
model's state_dict, so no ai8x model instantiation is required. Verifies:
  * archs are what we expect (v2 source, v3 target)
  * EVERY backbone tensor (keys not under 'pred_convs.') transfers
  * the ONLY tensors left at init are v3's detection heads (under 'pred_convs.')
  * no silent shape mismatches on backbone keys

Exit code 0 = warm-start will behave correctly; nonzero = problem found.
"""
import argparse
import sys
import torch


# v2 -> v3 backbone module renames. v3 folded v2's separate `aux_convs.*`
# (conv12_1/conv12_2 extra feature layers) into the backbone as `base.*`
# (same shapes), so the warm-start must remap the prefix or those two trained
# layers would be silently left at random init.
WARMSTART_REMAP = [("aux_convs.", "base.")]


def remap_key(k):
    for old, new in WARMSTART_REMAP:
        if k.startswith(old):
            return new + k[len(old):]
    return k


def load_sd(path):
    c = torch.load(path, map_location="cpu", weights_only=False)
    sd = c.get("state_dict", c)
    sd = {remap_key(k): v for k, v in sd.items()}
    return sd, c.get("arch"), c.get("epoch")


def is_head(key):
    # Detection heads live under self.pred_convs.* in v1/v2/v3.
    return key.startswith("pred_convs.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v2", required=True,
                    help="v2 source checkpoint (backbone donor)")
    ap.add_argument("--v3-ref", required=True,
                    help="v3 checkpoint used as stand-in for the v3 model state_dict")
    args = ap.parse_args()

    v2_sd, v2_arch, v2_ep = load_sd(args.v2)
    v3_sd, v3_arch, v3_ep = load_sd(args.v3_ref)

    print(f"v2 source : arch={v2_arch} epoch={v2_ep} tensors={len(v2_sd)}  ({args.v2})")
    print(f"v3 target : arch={v3_arch} epoch={v3_ep} tensors={len(v3_sd)}  ({args.v3_ref})")
    print()

    # The loader keeps v2 keys present in v3 with identical shape.
    matched = {k for k, v in v2_sd.items() if k in v3_sd and v3_sd[k].shape == v.shape}
    shape_mismatch = {k for k, v in v2_sd.items() if k in v3_sd and v3_sd[k].shape != v.shape}
    v2_only = set(v2_sd) - set(v3_sd)   # v2's renamed heads -> dropped
    v3_left_at_init = set(v3_sd) - matched  # v3 keys not filled by v2

    backbone_v3 = [k for k in v3_sd if not is_head(k)]
    head_v3 = [k for k in v3_sd if is_head(k)]
    unmatched_backbone = sorted(k for k in backbone_v3 if k not in matched)
    head_left_at_init = sorted(k for k in head_v3 if k not in matched)
    nonhead_left = sorted(k for k in v3_left_at_init if not is_head(k))

    print(f"MATCHED (transfer from v2): {len(matched)}/{len(v3_sd)} v3 tensors")
    print(f"  backbone matched : {len(backbone_v3) - len(unmatched_backbone)}/{len(backbone_v3)}")
    print(f"  left at v3 init  : {len(v3_left_at_init)} "
          f"({len(head_left_at_init)} head, {len(nonhead_left)} non-head)")
    print(f"  v2-only (dropped, e.g. v2 renamed heads): {len(v2_only)}")
    print(f"  shape mismatches : {len(shape_mismatch)}")
    print()

    ok = True

    if v2_arch not in (None, "ai85tinierssdfacev2"):
        print(f"[FAIL] v2 source arch is {v2_arch!r}, expected 'ai85tinierssdfacev2'. "
              f"Is this really v2's backbone?")
        ok = False
    if v3_arch not in (None, "ai85tinierssdfacev3"):
        print(f"[FAIL] v3 target arch is {v3_arch!r}, expected 'ai85tinierssdfacev3'.")
        ok = False

    if unmatched_backbone:
        ok = False
        print(f"[FAIL] {len(unmatched_backbone)} BACKBONE tensors did NOT transfer "
              f"(name/shape mismatch) -- backbone warm-start is incomplete:")
        for k in unmatched_backbone[:20]:
            print(f"         {k}  v3{tuple(v3_sd[k].shape)}")
    else:
        print("[OK]   every backbone tensor transfers from v2.")

    if nonhead_left:
        ok = False
        print(f"[FAIL] {len(nonhead_left)} NON-head tensors left at init "
              f"(expected only heads under pred_convs.):")
        for k in nonhead_left[:20]:
            print(f"         {k}")
    else:
        print("[OK]   the only tensors left at random init are detection heads.")

    if head_left_at_init:
        print(f"[OK]   {len(head_left_at_init)} head tensors stay at init as intended, e.g.:")
        for k in sorted({k.split('.op.')[0] if '.op.' in k else k
                         for k in head_left_at_init})[:10]:
            print(f"         {k}")

    if shape_mismatch:
        # Acceptable only if confined to heads; flag loudly regardless.
        nonhead_mismatch = sorted(k for k in shape_mismatch if not is_head(k))
        if nonhead_mismatch:
            ok = False
            print(f"[FAIL] backbone shape mismatch(es): {nonhead_mismatch[:10]}")
        else:
            print(f"[OK]   {len(shape_mismatch)} shape mismatch(es), all within heads.")

    frac = len(matched) / max(1, len(v3_sd))
    if frac < 0.5:
        ok = False
        print(f"[FAIL] only {frac:.0%} of v3 tensors matched -- wrong source checkpoint?")

    print()
    print("RESULT:", "PASS -- warm-start will transfer the v2 backbone correctly."
          if ok else "FAIL -- see above; do NOT spend a Kaggle run yet.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
