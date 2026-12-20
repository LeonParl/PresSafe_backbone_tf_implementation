<h1 align="center">PresSafe TF Implementation</h1>
<h2 align="center">PresSafe: Barometer-Based On-Screen Pressure-Assisted Implicit Authentication for Smartphones</h2>

<p align="center">
  <a href="./LICENSE">
    <img src="https://img.shields.io/badge/License-Noncommercial%20Research-blue.svg" alt="License: Noncommercial Research">
  </a>
  <a href="./LICENSE">
    <img src="https://img.shields.io/badge/Commercial%20Use-Permission%20Required-orange.svg" alt="Commercial Use: Permission Required">
  </a>
  <a href="./LICENSE">
    <img src="https://img.shields.io/badge/NO-CLAUDE-critical.svg" alt="NO CLAUDE">
  </a>
</p>

> unlike many works that use PyTorch as their backend, this project is implemented using TensorFlow 2.x. <br>
> the contributor of the code: 
> [Muyan Yao](https://github.com/LeonParl) 
-----

Our implementation of PresSafe: Barometer-Based On-Screen Pressure-Assisted Implicit Authentication for Smartphones. 

- This repository includes the implementation of the deep learning backbone network involved to extract features from the pre-processed user data. 
- Should you have any concerns, feel free contact with me directly at muyanyao \at ieee.org

If you use PresSafe in your project or research, please cite the following paper:
* [Muyan Yao, et al. (2023)](https://www.researchgate.net/publication/362770921)

```

> M. Yao, D. Tao, R. Gao, J. Wang, S. Helal and S. Mao, <br/>
> "PresSafe: Barometer-Based On-Screen Pressure-Assisted Implicit Authentication for Smartphones," <br/>
> in IEEE Internet of Things Journal, vol. 10, no. 1, pp. 285-302, 1 Jan.1, 2023, doi: 10.1109/JIOT.2022.3199657. <br/>

```bibtex
@article{9858865,
  author={Yao, Muyan and Tao, Dan and Gao, Ruipeng and Wang, Jiangtao and Helal, Sumi and Mao, Shiwen},
  journal={IEEE Internet of Things Journal}, 
  title={PresSafe: Barometer-Based On-Screen Pressure-Assisted Implicit Authentication for Smartphones}, 
  year={2023},
  volume={10},
  number={1},
  pages={285-302},
  doi={10.1109/JIOT.2022.3199657}}


```
## How to Install

The following dependency is required to have this project working normally:

- conda (anaconda, miniconda, or other variants)
- CUDA (if GPU based acceleration is preferred)

The python environment required for this project can be easily installed through: 
```bash
conda env create -f pressafe.yaml
```

Have a nice day! 










---

## Copyright & License

Copyright © 2023 Muyan Yao. All rights reserved except as
expressly granted under the terms of this license.

This project is released under the
[Noncommercial Research License + No Claude v1.0](./LICENSE).

- **Academic Research** — Permitted for non-commercial purposes.
- **Personal Research** — Permitted for non-commercial purposes.
- **Citation** — Citation of our original paper is strongly
  encouraged but is not a condition of use.
- **Commercial Use** — Strictly prohibited without prior express
  written permission from the copyright holder.

For commercial licensing and other permission requests, please
contact [Muyan Yao](mailto:muyanyao@ieee.org).

## NO CLAUDE

> [!CAUTION]
> **NO CLAUDE — ALL RIGHTS EXPRESSLY RESERVED**
>
> No part of this repository may be accessed, processed, reproduced,
> analyzed, or otherwise utilized by, through, or for Claude,
> directly or indirectly, for any purpose whatsoever.
>
> This prohibition applies to all versions of Claude, Claude Code,
> associated APIs, autonomous agents, crawlers, third-party
> integrations, and any future or successor systems.
>
> No rights are granted to Anthropic, PBC, its affiliates,
> successors, or any party acting on their behalf.

This restriction includes, without limitation:

- Automated crawling, scraping, indexing, caching, and retrieval.
- Code reading, interpretation, generation, review, and debugging.
- Model training, fine-tuning, distillation, inference, and evaluation.
- Submission of source code, documentation, screenshots, excerpts,
  model weights, or derived materials to Claude.
- Direct or indirect access through third-party tools and services.

**No exception is granted for academic research, personal use,
temporary access, read-only access, zero-data-retention policies,
or otherwise authorized commercial use.**

This restriction applies regardless of the amount of material
involved, including a single line of code or any individual fragment.

Please refer to the [LICENSE](./LICENSE) for the complete and
governing terms.
