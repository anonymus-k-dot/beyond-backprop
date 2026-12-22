# PCTK research log

## Starting configuration

The [presets](experiments/presets.json) retain the validation-selected MNIST settings for PCTK and its three comparison methods. They came from the tuning records at commit `013c5f1` with a hidden width of 256. The training runner uses them only with `--preset`.

The cleanup checks one update per method, individual loss calculations and joint acceptance. A short training run checks the complete PCTK path. These checks do not measure comparative performance.
