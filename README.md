# AcceleGrad#

Code accompanying [AcceleGrad#: Adaptive Geometry-Aware Acceleration](https://arxiv.org/abs/2612.45328) (NeurIPS 2026).

## Abstract

Modern neural-network optimizers occupy a three-way design space:
online adaptivity, architecture-aware geometry, and acceleration.
We introduce AcceleGrad#, an accelerated linear-coupling template that couples an adaptive anchor with a norm-induced sharp, mirror, or linear-minimization geometry branch.
The scalar-anchor specialization recovers the accelerated $O(1/K^2)$ rate for smooth convex objectives, while the diagonal-AdaGrad clipped-LMO training variant admits local $\mu$-Kurdyka-Lojasiewicz certificates: a generic conservative $O(K^{-1/4})$ rate and, in a SCION cross-entropy regime, a $O(K^{-1/3})$ last-iterate rate to a self-bounded mini-batch noise level.
On image classification and language modeling, the training variant improves over Euclidean AcceleGrad and remains competitive with recent non-Euclidean optimizers.
Using stochastic gradients directly in spectral oracles also reduces polar-computation time and optimizer overhead in practice.

## Repository structure

- [`accelegrad_sharp.py`](accelegrad_sharp.py): Optimizer class and norm backends.
- [`examples/cifar10/`](examples/cifar10/): CIFAR-10 training.
- [`examples/gpt2/`](examples/gpt2/): GPT-2 training.

## Usage

Parameter groups select a norm backend through `norm` and configure it through
`norm_kwargs`. Available backends are `Spectral`, `SpectralConv`, `Sign`,
`BiasRMS`, `ColNorm`, and `RowNorm`.

The `geometry_mode` controls the y update,
`lr` sets the geometry learning rate, `scale` sets each group's radius, and
`anchor_lr` sets a separate adaptive branch learning rate.

## Examples

For runnable experiments, see `examples/`.

Below, we provide default commands for CIFAR-10 and GPT-2.

- CIFAR-10: `examples/cifar10/train_cifar10_accelegrad_sharp.py`
  ```bash
  # CIFAR-10
  python examples/cifar10/train_cifar10_accelegrad_sharp.py
  ```

- GPT-2: `examples/gpt2/train_gpt_accelegrad_sharp.py`
  ```bash
  # GPT-2
  torchrun --standalone --nproc_per_node=4 \
      examples/gpt2/train_gpt_accelegrad_sharp.py
  ```

## Citation

If you find this work useful, please cite it as follows:


```bibtex
@inproceedings{goralija2026accelegrad,
  title     = {{AcceleGrad\#}: Adaptive Geometry-Aware Acceleration},
  author    = {Hanka Goralija and Francesco Tonin and Kimon Antonakopoulos and Alp Yurtsever and Volkan Cevher},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
}
```
