# Model Config Spec

All models use the same YAML spec:

```yaml
model:
  name: <FNO|LSM_2D|CRNO2d|WNO2d|WNO_old2d>
  config_version: 1
  config:
    # model-specific fields
```

Compatibility:
- `model.params` and `model.args` are accepted as aliases of `model.config`.
- Legacy model aliases are supported:
  - `LSM -> LSM_2D`
  - `CROP -> CRNO2d`
  - `WNO -> WNO2d`
  - `WNO_old -> WNO_old2d`

Model config implementations are centralized under `src/models/configs/`.
Example YAML files are centralized under `src/models/configs/examples/`.
