# Upstream

- **[Gufo](https://github.com/gufo-org/gufo) 0.45.0** (`3b440f24`), MIT,
  Copyright (c) 2026 gufo contributors:
  - the extension itself, from `src/models/nemochonk_nano`;
  - `pair/`, from `src/runtime/distributed` and `src/platform/os`, with only
    the include lines changed.
- **This repository** adds the split over two machines (`nemochonk_tp.hpp` and
  its use in the engine, runner, state layout and kernels), the BF16 exchange
  and their tests.
