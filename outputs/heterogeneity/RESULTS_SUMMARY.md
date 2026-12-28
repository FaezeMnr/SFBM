# Final independent yielding models: beta heterogeneity

Both fixed models were reproduced from the exact previous-paper cohort and specification before any random coefficient was introduced.

## Fixed-model reproduction

- Site 1: N=261, LL=-168.827754, AIC=347.656, reproduced=True.
- Site 2: N=192, LL=-79.783515, AIC=169.567, reproduced=True.

## Random-coefficient screen

Eight slopes were screened one at a time using normal mixing and 200-node Gauss-Hermite quadrature.

No slope met the unadjusted 5% boundary-adjusted likelihood-ratio screen.

## Multiplicity and stability

0 slope(s) remained supported at BH-FDR 5%.
8 of 8 decisions were stable when quadrature increased to 300 nodes.
No slope reached the sigma upper bound in either calculation.

## Interpretation

- A supported sigma indicates unobserved variation in a coefficient; it does not show that the raw predictor is normally distributed.
- Heterogeneity-in-the-mean models should be considered only for supported and identified random coefficients, using prespecified moderators.
- Event mean speed and event-wide opposing traffic are retained here to reproduce the previous paper exactly. The pre-decision project remains the outcome-leakage sensitivity analysis.
