# nemochonk-nano-tp2-gufo-extension

The TP=2 extension for NemoChonk Nano 95B-A7B: it runs the model on **two**
Strix Halo machines joined by USB4, with [Gufo](https://github.com/gufo-org/gufo).
For one machine, use the Nano that comes with Gufo.

<p align="center">
  <a href="docs/cat.html"><img src="docs/cat.jpg" alt="A cat on a window sill at night, snow falling over the houses behind it, a steaming cup beside it." width="760"></a>
</p>

<p align="center"><em>One prompt, one cat. The pair wrote this 1,056-line canvas scene at
<strong>128 tokens/s</strong>. The whole agent run, with thinking, 8 screenshots and one fix, took
<strong>6 min 11 s</strong> at 95 tokens/s on average. <a href="docs/cat.html">The page</a> is one file: save it and open it in a browser.</em></p>

| Work, one user, with MTP | One machine | Two machines |
| --- | ---: | ---: |
| Thinking and prose | 76.5 tokens/s | **98.6 tokens/s** |
| Code | 97.8 tokens/s | **101.7 tokens/s** |
| Reading a 45,000-token prompt | **14.5 s** | 16.2 s |

As of December 25, 2026, with Gufo 0.45.0: 8 texts of 700 tokens per row, the
same for both, temperature 1, min-p 0.005; one machine is the faster of the
two. The pair is as close to the original model as one machine: KL divergence
0.00146 and 0.00147 over 10,240 positions.

## Install

On **both** machines, with the same Gufo 0.45.0 build and its
[SDK](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/extensions.md#what-a-module-build-needs):

```sh
gufo extension install --replace-builtin \
  https://github.com/accemlcc/nemochonk-nano-tp2-gufo-extension@v0.2.0
```

Gufo asks for `--replace-builtin` because it already includes an extension
named `nemochonk_nano`: with the flag it loads this one instead.
`gufo extension remove nemochonk_nano` undoes that.

## Start a pair

Set up the USB4 link and the shared token as in Gufo's guide to
[two machines](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/two-machines/README.md).
The [model files](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/models/nemochonk-nano.md)
are the ones Gufo uses on one machine. Then start rank 0 and rank 1 with the
same options and files; here rank 0's address is `192.0.2.1` and the link is
`rdma0`, GID index 1:

```sh
MODEL=UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
MTP=mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf

# Rank 0, serves HTTP
gufo serve --port 8080 --sessions 4 llm --model "$MODEL" --mmproj mmproj-BF16.gguf \
  --speculative mtp --mtp-model "$MTP" --context 262144 \
  --tp-world-size 2 --tp-rank 0 --tp-bind 192.0.2.1:29600 --tp-transport tcp \
  --tp-token-file tp.token --tp-rdma-device rdma0 --tp-gid-index 1

# Rank 1
gufo serve --sessions 4 llm --model "$MODEL" --mmproj mmproj-BF16.gguf \
  --speculative mtp --mtp-model "$MTP" --context 262144 \
  --tp-world-size 2 --tp-rank 1 --tp-peer 192.0.2.1:29600 --tp-transport tcp \
  --tp-token-file tp.token --tp-rdma-device rdma0 --tp-gid-index 1
```

**Keep `--tp-transport tcp`.** It sends the small control and cache messages
over the ordinary network; the model's own exchanges stay on USB4, and the
speed is the same. Without it a pair can stop with `TP bulk connection lost`:
when the USB4 RDMA driver's queue is full, it refuses a small message but uses
up its sequence number, and the other machine waits for that number until the
connection gives up. The same load stopped a pair after 61 and 12 seconds
without the option, and ran for 102 and 242 seconds with it, until the test
ended. These messages aren't encrypted, so use a network the two machines own.

## How it splits the model

Each machine holds half of every routed and shared expert, dense layer, GDP
head and attention query head, and the two add their partial sums in BF16 over
RDMA. While the model reads a prompt, the exchanges overlap the next piece of
work. Rank 1 follows rank 0's draft counts, so both check the same drafts.

## Limits

- Built and tested with Gufo 0.45.0 only, on two Ryzen AI Max machines
  (`gfx1151`) with Linux. The module carries a copy of Gufo's RDMA communicator
  (`pair/`), because Gufo 0.45.0 doesn't export it to modules, so it refuses
  other extension API revisions.
- Long prompts read a little slower than on one machine.
- The model code is that of Gufo 0.45.0. Later improvements to Gufo's own Nano
  arrive here with an update of this extension.
- The weights have [their own license](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md).

## Updating for a newer Gufo

The code is Gufo's `src/models/nemochonk_nano` with the pair added.
`tools/import-from-gufo.sh` copies it from a Gufo checkout and adapts the
includes; see [UPSTREAM.md](UPSTREAM.md).

## License and maintainer

[MIT](LICENSE), like Gufo. Maintained by [@accemlcc](https://github.com/accemlcc).
