# Using the rotation regularizer in SwinIR and Restormer

The training code uses one rotation index for the inputs, targets, and regularized layers in a mini-batch. The following links trace one training step in the two implementations.

| Step | SwinIR | Restormer |
| --- | --- | --- |
| Training entry point | [main_train_psnr_loss.py](../KAIR_EQ/main_train_psnr_loss.py) | [train_loss.py](../Restormer_EQ/basicsr/train_loss.py) |
| Prepare training pairs and assemble the loss | [model_plain.py](../KAIR_EQ/models/model_plain.py) | [image_restoration_model.py](../Restormer_EQ/basicsr/models/image_restoration_model.py) |
| Pass the rotation index to child modules | [My_module.py](../KAIR_EQ/models/My_module.py) | [My_module.py](../Restormer_EQ/basicsr/models/archs/My_module.py) |
| Compute a layer discrepancy | [F_Conv_YL.py](../KAIR_EQ/models/F_Conv_YL.py) | [F_Conv_YL.py](../Restormer_EQ/basicsr/models/archs/F_Conv_YL.py) |
| Locate the regularized layers | [network_swinir_loss.py](../KAIR_EQ/models/network_swinir_loss.py) | [restormer_loss_arch.py](../Restormer_EQ/basicsr/models/archs/restormer_loss_arch.py) |

## Follow one training step

1. **Prepare paired views.** SwinIR uses `feed_data_loss`. Restormer uses `feed_train_data_loss`. Given an index `n`, each function rotates both the degraded images and their restoration targets by `n` quarter turns. It concatenates each original batch with its rotated batch along dimension zero. For a batch of size B, feature rows `i` and `B + i` belong to the same training example. Use square training patches when sampling odd quarter turns so that the two views have compatible spatial dimensions.
2. **Set the rotation state.** In `optimize_parameters_loss`, the trainer calls `rot_num_in(rot_num=n)` on the underlying network before the forward pass. `MyModule` stores `rot_num` and passes it to immediate children that expose this state. When adding a regularized layer below a new container, check that each intermediate container forwards the index to its children.
3. **Compare intermediate features.** In training mode, `MyConv.forward` applies its convolution to the full batch and splits the feature maps into the two halves. It spatially rotates the original features and cyclically shifts the rotated-input features within each channel group. It stores the norm of their difference in `rot_eq_loss` and returns the convolution output. The output channel count at this point must be divisible by `tranNum` (four by default).
4. **Assemble the objective.** After the forward pass, `fliter_reg` (spelling in the code) sums `rot_eq_loss` over the `MyConv` instances. Each trainer adds this sum, weighted by `lamda`, to its restoration loss before backpropagation. The two linked trainers set `lamda = 1e-9`. Use the implementation's norm and reduction when comparing loss values across runs.

## Choose the integration point

**SwinIR.** In `Mlp`, the two token-wise projections use `MyConv` with a 1 × 1 kernel. The forward method receives `H` and `W` and reshapes the token sequence to a spatial grid before the projections. The attention output projection also uses `MyConv`, while the QKV projection uses `nn.Linear`. Follow the layout handling in these blocks when adapting another token-based backbone.

**Restormer.** In `FeedForward`, the input and output projections use 1 × 1 `MyConv` layers. The depthwise convolution between them uses `nn.Conv2d`. The attention output projection and overlapping patch embedding give further examples at different kernel sizes. To see which layers contribute to the objective, start from the `MyConv` instances in `restormer_loss_arch.py`.

## Evaluation

Set the network to evaluation mode and supply the ordinary input batch. In this mode `MyConv.forward` returns `self.conv(x)` directly. Paired targets, rotation-state updates, and discrepancy collection are training steps. To check this behavior for an adapted layer, compare its evaluation output with the output of its wrapped convolution on the same tensor and weights.
