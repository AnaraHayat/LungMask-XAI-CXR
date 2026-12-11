# Model checkpoints

ExplainCXR looks for trained checkpoints in this folder. Model weights are not
committed to the repository. Add one or more individual checkpoints, or all
three ensemble members:

```text
models/
├── best_convnextv2_tiny.pt
├── best_maxvit_tiny_tf_224.pt
├── best_deit3_small_patch16_224.pt
└── best_mobilenetv4_conv_small.pt
```

The filename only needs to contain the model name. For example, all of these are
recognised as ConvNeXtV2-Tiny:

```text
convnextv2_tiny.pt
best_convnextv2_tiny_seed42.pt
convnextv2_tiny_seed42_frac1.0_none_selmacro_f1.pt
```

## Ensemble

The app offers an **ensemble** option when all three of these are present:

- ConvNeXtV2-Tiny
- MaxViT-Tiny
- DeiT III-Small

The ensemble averages the class probabilities of the three checkpoints, with
horizontal-flip averaging at test time. It needs one checkpoint per architecture;
extra seeds are not averaged by the app. Use `ensemble_inference.py` with repeated
`--checkpoint KEY=PATH` arguments if the files are outside this folder or if you
want to choose a particular seed for each member.

The app hides any model whose checkpoint is missing. The default is the ensemble
when all three members are available; otherwise it falls back to ConvNeXtV2-Tiny,
which had the best mean macro-F1 in the three-seed study.

You can download checkpoints from the Kaggle training notebook:

```text
/kaggle/working/outputs/transfer_pneumonia/best_*.pt
```

Do not commit `.pt` files. They are ignored by `.gitignore`.
