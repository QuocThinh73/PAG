# Prefix Action Guidance for Training-Free Asynchronous Action Chunking

Prefix Action Guidance (PAG) is a training-free sampling method for asynchronous execution of flow-based action chunking policies. At every sampling step, PAG sets the prefix of the new chunk to the actions the robot has already committed to, and leaves the remaining actions free to adapt to the new observation. It needs one policy evaluation per step, the same as naive sampling.

## Installation

```bash
git clone https://github.com/QuocThinh73/PAG.git
cd PAG
```

The code for each benchmark is on its own branch. Switch to the one you want to run, then follow the README on that branch.

For Kinetix:

```bash
git switch sim/kinetix
```

For LIBERO:

```bash
git switch sim/libero
```

<!-- TODO: Restore this section with the final citation after review.
## Citation

```bibtex
@article{pag,
  title={Prefix Action Guidance for Training-Free Asynchronous Action Chunking},
  author={Anonymous Authors}
}
```
-->
