# Efficiency Benchmark Report

This benchmark emphasizes early-learning efficiency rather than only final loss.

## Best By Validation Loss
- `rhm` on `tinystories` `150000` bytes: loss `4.1046`, runtime `26.41s`, params `147192`
- `rhm` on `fineweb_edu` `150000` bytes: loss `4.1577`, runtime `26.58s`, params `147192`
- `current_best` on `tinystories` `150000` bytes: loss `4.1589`, runtime `15.00s`, params `136134`
- `transformer` on `fineweb_edu` `150000` bytes: loss `4.2492`, runtime `0.15s`, params `158145`
- `transformer` on `tinystories` `150000` bytes: loss `4.2680`, runtime `0.13s`, params `158145`

## Best By Loss Drop Per Second
- `gru` on `tinystories` `150000` bytes: `13.336215` loss/sec
- `transformer` on `tinystories` `150000` bytes: `10.399073` loss/sec
- `transformer` on `fineweb_edu` `150000` bytes: `8.701885` loss/sec
- `gru` on `fineweb_edu` `150000` bytes: `3.366858` loss/sec
- `current_best` on `tinystories` `150000` bytes: `0.092497` loss/sec

## Best By Loss Drop Per Million Tokens Seen
- `current_best` on `tinystories` `150000` bytes: `225.7697` loss / 1M train tokens
- `rhm` on `tinystories` `150000` bytes: `223.1997` loss / 1M train tokens
- `rhm` on `fineweb_edu` `150000` bytes: `215.4377` loss / 1M train tokens
- `transformer` on `tinystories` `150000` bytes: `213.9790` loss / 1M train tokens
- `transformer` on `fineweb_edu` `150000` bytes: `213.4684` loss / 1M train tokens
