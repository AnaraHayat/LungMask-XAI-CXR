# Model checkpoints

ExplainCXR looks for trained checkpoints in this folder. Model weights are not
committed to the repository. Add at least one of these files:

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

The app hides any model whose checkpoint is missing. The default is
ConvNeXtV2-Tiny, which had the best mean macro-F1 in the three-seed study.

You can download a checkpoint from the Kaggle training notebook:

```text
/kaggle/working/outputs/transfer_pneumonia/best_*.pt
```

Do not commit `.pt` files. They are ignored by `.gitignore`.
