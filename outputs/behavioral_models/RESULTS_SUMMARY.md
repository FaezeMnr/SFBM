# One-anchor model results

## Identification

- Site 1 scale is fixed at `mu_S1 = 1`.
- Site 2 scale is estimated as `mu_S2 = exp(LOG_MU_S2)`.
- Pooled-z-scored vehicle mean speed is the sole shared structural coefficient.
- Every other eligible coefficient in Model 3m is site-specific, except the
  explicitly Site-1-only pedestrian crossing speed/group and the site-specific
  morning/PM time indicators.
- Model 4 uses the requested site-only allocation. Vehicle mean speed is the
  sole exception because it must occur at both sites to identify the scale.

## Main estimates

| Model | N | k | Log-likelihood | AIC | BIC | Estimated mu_S2 |
|---|---:|---:|---:|---:|---:|---:|
| Model 1: Site 1 only | 261 | 14 | -288.425 | 604.850 | 654.753 | n/a |
| Model 2: revised Site 2 only | 192 | 10 | -56.079 | 132.158 | 164.733 | n/a |
| Model 3m: one anchor, other effects separate | 453 | 24 | -344.504 | 737.008 | 835.790 | 1.883 |
| Model 4: requested site-only allocation | 453 | 17 | -359.175 | 752.350 | 822.321 | 0.759 |

Model 2 retains all available Site 2 effects except pedestrian crossing speed
and pedestrian group, which are the only two excluded variables.

Model 1 is the unrestricted Site 1 benchmark and includes vehicle hard-stop
duration and stopped-at-line. Model 4 continues to exclude those two Site 1
effects under its prespecified site-only allocation.

For Model 3m, the 95% confidence interval for `mu_S2` is 0.439 to 8.075 and
the test of `mu_S2 = 1` has p = 0.394. Thus the point estimate is in the
requested 1--2 range, but the scale is imprecisely estimated and is not
statistically distinguishable from 1.

For Model 4, the 95% confidence interval is 0.298 to 1.937 and the test of
`mu_S2 = 1` has p = 0.564.

## Model 3m versus Model 4

The requested Model 4 exclusions are rejected jointly:

- LR statistic = 29.342
- degrees of freedom = 7
- p = 0.000125

Model 3m therefore has substantially better likelihood and AIC. Model 4 has a
lower BIC because it removes seven parameters, but it should not be described
as empirically equivalent to Model 3m. In particular, hard-stop time and
stopped-at-line are significant at Site 1 in Model 3m, so removing their Site 1
effects accounts for part of the loss of fit.

## Interpretation caution

Vehicle mean speed identifies a numerically reasonable Model 3m scale, but it
is measured across the interaction and may partly reflect the yielding response.
The scale result should therefore be presented as a sensitivity specification,
not as a camera-only causal effect.
