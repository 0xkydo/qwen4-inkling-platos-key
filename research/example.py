"""Fit a rectangular map and test both Inkling write modes on synthetic CPU data."""
import torch

from plato.v3_engine import V3LM, apply_map_v3, fit_procrustes_v3


def main():
    # Repeated subject IDs stay together in the inner folds. The last two rows
    # represent a new subject and never participate in fitting.
    x = torch.randn(42, 4, generator=torch.Generator().manual_seed(7))
    y = 2 * x[:, [2, 0, 3, 1]] + torch.arange(4)
    y = torch.cat([y, torch.ones(42, 2)], dim=1)
    m = fit_procrustes_v3(x[:40], y[:40], subject_groups=[str(i // 2) for i in range(40)])
    predicted = apply_map_v3(m, x[40:])
    torch.testing.assert_close(predicted, y[40:], atol=1e-5, rtol=1e-5)
    print(f"Synthetic R {tuple(m['R'].shape)}, scale {m['s']:.5f}, {m['scale_mode']}")

    # Invoke the same hook as the depth-6 experiment. Only the middle token changes.
    hs = torch.zeros(1, 3, 6, dtype=torch.bfloat16)
    bs = hs.unsqueeze(-2).clone()
    for mode in ('hs_and_bs', 'full_state'):
        changed = V3LM._apply_inkling_patch(
            None, mode, predicted[:1], hs, bs, hs, bs, None, None,
            torch.tensor([0]), torch.tensor([1]), None)
        for i, dest in enumerate(changed[:4]):
            expected = torch.zeros_like(dest)
            if i < 2 or mode == 'full_state':
                expected[0, 1] = predicted[0].bfloat16()
            torch.testing.assert_close(dest, expected, rtol=0, atol=0)
        print(mode, 'live states, reset copies and neighboring tokens verified')


if __name__ == '__main__':
    main()
