---
title: "Building an LLM inference server from scratch"
date: 2026-12-21
description: "A guide to LLM serving: from a brute-force loop to a production-grade PyTorch server for Llama 3.1 8B, benchmarked against vLLM and SGLang on one H100, with a step-through diagram and short code for each idea."
tags:
  - llm-inference
  - llm-serving
  - kv-cache
  - gpu
draft: false
---

<link rel="stylesheet" href="../assets/llm-serving/post.css?v=493ab7cc">

Large language models (LLMs) generate text one token at a time, and a server has to do this for many users at once on the same GPU. **LLM serving** covers the techniques that make this efficient: how requests are batched, how memory is managed, and how work is divided between the CPU and the GPU.

This post is a guide to LLM serving, built from scratch in PyTorch. We start with a brute-force version (v0), which serves one request at a time and runs the model over the whole text again for every new token. We then optimize it one idea at a time (caching, batching, paged memory, faster kernels, CPU–GPU overlap, prefix caching) until it is a production-grade system.

We benchmark every version under the same load: 128 concurrent users replaying chat requests to Llama 3.1 8B Instruct on one NVIDIA H100 GPU with 80 GB of memory. The brute-force version sends **12 tokens per second**, and the optimized server (v9) sends **5,791**. On the same GPU, with the same requests and limits, two widely used open-source servers send **5,603** (vLLM) and **5,502** (SGLang). The [setup](#benchmarking-methodology) is described below, and the [results](#results) are at the end.

### Prerequisites

We assume familiarity with the transformer architecture, and with how attention uses queries, keys and values. Each version is presented in four parts: the problem, a diagram to step through, the code that changes, and the measured result. The full server is in [the GitHub repository](https://github.com/prabhavag/llm-serving-benchmarking).

### Serving Metrics

A server has two goals: to generate as much text as possible for all users together (**throughput**), and to keep each user’s wait short (**latency**). We measure them as follows:

<figure class="arch-card" aria-label="Life of one request">
<div class="arch-title">Request timeline</div>
<div class="life">
<div class="life-part" style="flex:46"><div class="lane"><span class="seg t-h" style="flex:16">queue</span><span class="seg t-b" style="flex:30">prompt</span></div><span class="life-name">time to first token (TTFT)</span></div>
<div class="life-part" style="flex:54"><div class="lane"><span class="seg t-c" style="flex:1">1st</span><span class="seg t-c" style="flex:1">2nd</span><span class="seg t-c" style="flex:1">3rd</span><span class="seg t-c" style="flex:1">4th</span><span class="seg t-c" style="flex:1">…</span></div><span class="life-name">time per output token (TPOT)</span></div>
</div>
<figcaption>Fig 1. Timeline of one request.</figcaption>
</figure>

- **Throughput:** tokens per second sent by the server, summed over all users.
- **Time to first token (TTFT):** the time from sending a request to receiving the first token of the reply, including the time in the queue.
- **Time per output token (TPOT):** the average time between two tokens after the first.
- **Goodput:** requests per second that are answered fast enough. Our limits are a TTFT of 1 second and a TPOT of 50 ms.

Processing more requests together raises throughput, but each request can take longer. Most of the optimizations below are about raising throughput while keeping the latency low.

### Benchmarking Methodology

All versions, as well as vLLM and SGLang, are benchmarked with the same setup:

<div class="table-container">
<table>
<tbody>
<tr><td><strong>Model</strong></td><td>Llama 3.1 8B Instruct in BF16 (16 GB of weights)</td></tr>
<tr><td><strong>GPU</strong></td><td>One NVIDIA H100 SXM: 80 GB of HBM3 memory, 3.35 TB/s memory bandwidth, 700 W</td></tr>
<tr><td><strong>CPU</strong></td><td>Intel Xeon Platinum 8470</td></tr>
<tr><td><strong>Traffic</strong></td><td>A replay of chat requests, most of them in multi-turn conversations. The median prompt has 1,162 tokens and the average reply 168.</td></tr>
<tr><td><strong>Concurrency</strong></td><td>128 users. Each sends the next request as soon as the previous reply is complete.</td></tr>
<tr><td><strong>Server limits</strong></td><td>Up to 128 requests in a batch, 40 GiB of KV cache, 8,192 tokens per pass</td></tr>
<tr><td><strong>Measurement</strong></td><td>30 seconds of warm-up, then 600 seconds of measurement. We report the average over the 600 seconds.</td></tr>
</tbody>
</table>
</div>

Every server gets the same requests in the same order and generates the same number of tokens for each, so the numbers can be compared directly.

The early versions can’t use all of these limits. v0 and v1 serve one request at a time. v2 serves eight: with 16, it ran out of GPU memory, because its attention code stores a score for every pair of tokens while reading the prompts. We use eight for v3 too, to compare them fairly. From v4 on, up to 128 requests share the 40 GiB cache.

A few sections add a smaller test to isolate one effect, and describe it there.

<details>
<summary>Benchmark details</summary>
<ul>
<li><strong>Requests:</strong> 31,732 requests from 15,636 conversations, with text from LMSYS-Chat-1M. Each question in a conversation is one request, and its prompt contains the whole chat so far. 73% of the requests belong to conversations with several turns, and each conversation starts with one of six system prompts of about 1,000 tokens.</li>
<li><strong>Prompt length:</strong> 1,162 tokens at the median, 2,033 at p90 and 3,815 at p99.</li>
<li><strong>Reply length:</strong> 124 tokens at the median, 392 at p90 and 609 at p99. Each request has its own length, taken from the recorded chat, and every server generates exactly that many tokens for it. Every server uses greedy decoding (it picks the token with the highest score), which keeps the cost of picking a token small and lets us compare the replies with v0.</li>
<li><strong>Order:</strong> we simulate when each message would arrive. New conversations follow the gaps in a trace from Azure, and follow-up questions come after a user delay based on WildChat. The benchmark uses only the resulting order, not the times. All servers get the requests in the same order, but a faster server gets further through the list.</li>
<li><strong>Load:</strong> 128 requests are in progress at any time, either running or in the server’s queue. We call this 128 users: each one sends the next request in the list as soon as its last reply is complete. A follow-up question waits for the answer before it.</li>
<li><strong>Settings:</strong> up to 128 requests in a batch, 40 GiB of KV cache (room for 327,680 tokens) and at most 8,192 tokens per pass, for v4 to v11 as well as vLLM 0.11.0 and SGLang 0.5.4.post3. A page holds 16 tokens, except in SGLang, where it holds 1 by default. Prefix caching is on for v9 to v11, vLLM and SGLang.</li>
<li><strong>Timing:</strong> the users start over 10 seconds, followed by 30 seconds of warm-up and one measurement window of 600 seconds.</li>
<li><strong>Averaging:</strong> throughput is every token sent in the window divided by 600 seconds. TTFT, TPOT and goodput count the requests that start and finish in the window.</li>
<li><strong>Correctness:</strong> before the benchmark, we compared every version with v0 on the H100, with 200 prompts and 64 tokens for each. The replies differ only where two tokens are almost tied, which rounding in BF16 can flip.</li>
<li><strong>Reproducing:</strong> the commands are in <a href="https://github.com/prabhavag/llm-serving-benchmarking#reproduce-the-blog-posts-numbers" class="external">the repository’s README</a>.</li>
</ul>
</details>

<figure class="arch-card" aria-label="Server architecture, and which version changes each part">
<div class="arch-title">Server architecture</div>
<div class="arch-flow">
<div class="arch-node"><strong>Scheduler</strong><span>Picks the requests for the next pass.</span><span class="arch-tag"><b>v2</b> static batching</span><span class="arch-tag"><b>v3</b> continuous batching</span><span class="arch-tag"><b>v6</b> chunked prefill</span><span class="arch-tag"><b>v6b</b> prefill and decode on separate GPUs</span></div>
<div class="arch-node"><strong>Model</strong><span>Turns tokens into scores for the next token.</span><span class="arch-tag"><b>v0</b> reads all tokens each time</span><span class="arch-tag"><b>v5</b> paged attention</span><span class="arch-tag"><b>v7</b> fused kernels, CUDA graphs</span><span class="arch-tag"><b>v11</b> speculative decoding</span></div>
<div class="arch-node"><strong>KV cache</strong><span>Stores what was computed for earlier tokens.</span><span class="arch-tag"><b>v1</b> KV caching</span><span class="arch-tag"><b>v4</b> paged memory</span><span class="arch-tag"><b>v9</b> prefix caching by hash</span><span class="arch-tag"><b>v10</b> prefix caching by radix tree</span></div>
<div class="arch-node"><strong>Sampling and streaming</strong><span>Picks the token and sends its text.</span><span class="arch-tag"><b>v8</b> batched sampling, CPU–GPU overlap</span></div>
</div>
<figcaption>Fig 2. The parts of the server, and the versions that change each of them.</figcaption>
</figure>

## v0 · Autoregressive Decoding

<p class="sec-sub">For every new token, run the model over the whole text again.</p>

The model takes the tokens of the text so far and returns a score for every token in its vocabulary at every position. These scores are called **logits**, and they form a table of shape `[length, vocab_size]`. Here `length` is the current number of tokens.

To generate a reply, we repeat three steps:

1. Run the model over all tokens so far.
2. Pick the token with the highest score in the last row (**greedy decoding**).
3. Append it to the text, so that the next pass has one more row, and the last row is again the one we need.

<iframe class="viz-frame" src="assets/llm-serving/#v0" title="v0 · Autoregressive Decoding: step-through diagram" loading="lazy" style="height:434px"></iframe>

We can see that most of the work is repeated. To generate three tokens after a three-token prompt, the model reads 3 + 4 + 5 = 12 tokens, but only 5 of them are different. For a prompt of P tokens and a reply of N tokens, it reads about P × N + N²/2 tokens in total.

<details class="impl-box">
<summary class="impl-title">How to build v0</summary>

```python
def generate(prompt, max_new_tokens):
    tokens = list(prompt)                # the text so far, no padding
    for _ in range(max_new_tokens):
        scores = model(tokens)           # [len(tokens), vocab_size]
        next_token = argmax(scores[-1])  # row of the newest token
        tokens.append(next_token)        # one row more next time
        yield next_token
```

`model` is the neural network. We look inside it in v1.

`scores[-1]` is correct because `tokens` has no padding. If the text were stored in a buffer of fixed length, the last row would belong to an empty slot, and we would have to pick the row of the last real token instead.

The full server also stops when the model picks its special “end of text” token. In the benchmark it ignores that token and generates a set number of tokens for each request, so that all servers do the same work.

</details>

Full code: [`Engine._next`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/engines/base.py#L81)

<div class="gpu-stat"><span class="stat-tag">v0 · H100</span><span><strong>12 tokens/s</strong>. Requests are served one at a time, and each token takes 79 ms for prompts of about 1,200 tokens.</span></div>

## v1 · KV Caching

<p class="sec-sub">Save the keys and values of earlier tokens, and read only the new token.</p>

In a transformer, tokens interact only in attention. There, each token is projected into three vectors. Its **query** describes what it is looking for, its **key** what it has to offer, and its **value** is the content it passes on. A new token compares its query with the keys of all earlier tokens and takes a weighted sum of their values.

Attention is causal: earlier tokens never look at later ones. So appending “blue” can’t change the key or value of “The”, “sky” or “is”, and we don’t need to compute them again. We store them in GPU memory, for each of the model’s 32 layers. This store is called the **KV cache**.

<iframe class="viz-frame" src="assets/llm-serving/#v1" title="v1 · KV Caching: step-through diagram" loading="lazy" style="height:418px"></iframe>

Generation now has two phases, which we will refer to throughout the post:

- **Prefill:** reads the whole prompt in one pass, fills the cache, and produces the first token.
- **Decode:** reads one token per pass, the one generated last, and produces the next.

A token that was just generated is not in the cache yet. It is added when the next pass reads it.

<details class="impl-box">
<summary class="impl-title">How to build v1</summary>

<div class="impl-sub">Prefill and decode loop</div>

```python
def generate(prompt, max_new_tokens):
    # One cache per layer, with room for the whole text.
    # cache.k, cache.v: [1, nKV, len(prompt) + max_new_tokens, Hs]
    cache = new_cache(rows=1, columns=len(prompt) + max_new_tokens)

    new_tokens = list(prompt)  # not read by the model yet
    cached = 0                 # how many tokens are in the cache
    for _ in range(max_new_tokens):
        scores = model(new_tokens, start=cached, cache=cache)
        cached += len(new_tokens)
        next_token = argmax(scores[-1])
        new_tokens = [next_token]      # all the next pass reads
        yield next_token
```

<div class="impl-sub">Forward pass</div>

The comments give the shape of each tensor. `B` is the batch size, `T` the number of tokens read in this pass, and `D` the size of the hidden state, 4,096.

```python
def model(tokens, start, cache):
    x = embed(tokens)            # [1, T, D]
    for layer in range(LAYERS):  # 32
        # Attention is the only step where tokens look at each other.
        x = x + o_proj(attention(norm(x), start, cache[layer]))
        x = x + mlp(norm(x))
    return unembed(norm(x))[0]   # [T, vocab_size]
```

`embed` turns tokens into vectors, and `unembed` turns the result into scores. `o_proj` is one more matrix after attention, and `mlp` is the feed-forward part. Every layer has its own weights. These steps stay the same in later versions. What changes is mostly `attention`, and what we pass to it.

<div class="impl-sub">Attention with a KV cache</div>

Llama 3.1 8B has `nH` = 32 query heads, but only `nKV` = 8 heads for keys and values. The size of a head, `Hs`, is 128. `attend` uses each key/value head for four query heads, joins the heads, and returns `[B, T, D]`.

```python
def attention(x, start, cache):
    # cache.k, cache.v: [1, nKV, len(prompt) + max_new_tokens, Hs]
    B, T, D = x.shape  # B is 1 (one request), T new tokens
    q, k, v = make_qkv(x, start)
    # q: [B, nH, T, Hs]    k, v: [B, nKV, T, Hs]

    # The first new token sits at position `start`.
    end = start + T
    cache.k[:, :, start:end] = k
    cache.v[:, :, start:end] = v
    # Each new token looks at itself and everything before it.
    keys = cache.k[:, :, :end]  # [B, nKV, end, Hs]
    values = cache.v[:, :, :end]
    return attend(q, keys, values)
```

The model has to know the order of the words, so `make_qkv` encodes each token’s position in the text into its query and key. v0 always read the whole text and could count from 0. v1 reads only the new token, so `start` tells it where in the text that token is.

<div class="impl-sub">Common pitfalls</div>

- **Don’t restart positions at 0.** With three tokens in the cache, the next one is at position 3, even though it is the only token in the pass. Without `start`, every new token would look like the first word of the text.
- **Prefill still needs the causal mask.** `attend` has to hide later prompt tokens from earlier ones.

</details>

Full code: [`Engine._next`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/engines/base.py#L81)

<div class="gpu-stat"><span class="stat-tag">v1 · H100</span><span><strong>66 tokens/s</strong>, 5.4× v0. On the same requests, the time per token falls from 79 to 15 ms.</span></div>

### Compute-Bound Prefill, Memory-Bound Decode

v1 reads one token per pass where v0 reads more than 1,200, yet a pass is only about five times faster. Why isn’t the gain larger? A GPU has thousands of arithmetic units and one large memory. In every pass, all the weights have to travel from the memory to those units, whether the pass reads one token or a thousand. We can estimate the best possible times from [NVIDIA’s specifications](https://www.nvidia.com/en-us/data-center/h100/) of the H100:

- **Fetching the weights:** the model has 8 billion weights of 2 bytes each, or 16 GB. 1 GB of this is the embedding table, which holds one vector for every token in the vocabulary, and a pass reads only the vectors of its own tokens. So it has to fetch the other 15 GB, or 7.5 billion weights. At 3.35 TB/s, this takes 4.5 ms.
- **Arithmetic:** each token needs one multiplication and one addition for each of these 7.5 billion weights, or about 15 billion operations. At 989 trillion BF16 operations per second (NVIDIA lists twice that, for weights that are half zeros), this takes 0.015 ms per token. The count includes computing the queries, keys and values. It leaves out comparing a query with the earlier keys and summing their values, which adds only about 0.5 billion operations for every 1,000 earlier tokens.

<div class="cost-grid" role="region" aria-label="Prefill compute-bound versus decode memory-bound comparison">
<div class="metric-card">
<div class="metric-name">Prefill: read 1,000 tokens in one pass</div>
<div class="cost-row"><span>fetch weights</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:30%"></div></div><span class="metric-val">4.5 ms</span></div>
<div class="cost-row best"><span>arithmetic</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:100%"></div></div><span class="metric-val">15 ms</span></div>
<p class="metric-note"><strong>Compute-bound:</strong> the arithmetic units are the limit. They are fully used.</p>
</div>
<div class="metric-card">
<div class="metric-name">Decode: read 1 token in one pass</div>
<div class="cost-row best"><span>fetch weights</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:30%"></div></div><span class="metric-val">4.5 ms</span></div>
<div class="cost-row"><span>arithmetic</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:.4%"></div></div><span class="metric-val">0.015 ms</span></div>
<p class="metric-note"><strong>Memory-bound:</strong> fetching is the limit. The arithmetic units sit idle almost the whole time.</p>
</div>
</div>

In decode, every pass has to fetch the weights, and it produces one token. So one user gets at most one token every 4.5 ms, or about 220 tokens per second, and most of the GPU’s arithmetic goes unused. (v11 gets past this limit by producing several tokens in one pass.) These are estimates of the limit, and v1 is slower on the real GPU: in a test with one user, the first token after a prompt of about 1,000 tokens took 62 ms, and each later token 14 ms. Part of that gap is the CPU, which hands work to the GPU in many small pieces. We come back to it in v7 and v8. First, we fill the idle arithmetic units with the requests of other users.

## v2 · Static Batching

<p class="sec-sub">Fetch the weights once, and use them for several requests.</p>

We run several requests through the model together, as a **batch**. Fetching the weights once now produces a token for each of them. The model expects a rectangular table with one row per request, so shorter prompts are filled up with dummy **padding** tokens. We put them on the left. Then all prompts end in the same column, and each decode pass adds one new column for the whole batch.

The diagram shows the KV cache of a server with four rows. Each step is one pass. Requests A to D run as one batch, while E, F and G wait in the queue. The replies differ in length: C needs only 2 decode passes, and B needs 8.

<iframe class="viz-frame" src="assets/llm-serving/#v2" title="v2 · Static Batching: step-through diagram" loading="lazy" style="height:613px"></iframe>

The batch stays together until its longest reply is complete. C finishes early, but its row keeps running on dummy tokens while E waits.

<details class="impl-box">
<summary class="impl-title">How to build v2</summary>

A request keeps its `text`: the prompt, followed by the reply so far. `emit` sends a new token to the user and adds it to `text`, and `done` becomes true when the reply is complete.

`waiting` is the queue of requests. `ROWS` is the batch size, 8 in our benchmark.

<div class="impl-sub">Static batching loop</div>

```python
def serve():
    while waiting:
        # Take the next requests, and finish all of them first.
        count = min(ROWS, len(waiting))
        run_batch([waiting.popleft() for _ in range(count)])

def run_batch(batch):
    # Left padding, so that all prompts end in the same column:
    #   A:  The   sky   is    so    very  blue
    #   B:  PAD   PAD   PAD   I     like  tea
    width = max(len(r.text) for r in batch)
    pads = [width - len(r.text) for r in batch]
    tokens = [[PAD] * pad + r.text for pad, r in zip(pads, batch)]

    # One cache row per request, with room for the longest reply.
    # cache.k, cache.v: [B, nKV, width + longest_reply, Hs]
    longest_reply = max(r.max_new_tokens for r in batch)
    cache = new_cache(rows=len(batch), columns=width + longest_reply)
    start = 0  # the first column that is not in the cache yet

    while not all(r.done for r in batch):
        # First pass: prefill, reads the whole table above.
        # Later passes: decode, each reads one new column.
        scores = model(tokens, start, torch.tensor(pads), cache)
        start += len(tokens[0])
        for request, logits in zip(batch, scores):
            if not request.done:
                request.emit(argmax(logits[-1]))  # after its last token
        # A finished row still runs, on a dummy token.
        tokens = [[PAD if r.done else r.text[-1]] for r in batch]
```

All rows share one `start`, so in every pass they all write to the same columns of the cache. This is why the prompts have to end in the same column, with the padding on the left.

<div class="impl-sub">Attention with left padding</div>

`model` is v1’s. It now also passes `pads` on to `attention`, and returns the scores of all rows. `make_qkv` now gets a position for every token, and `attend` gets a table that says who may look at whom.

```python
def attention(x, start, pads, cache):
    # cache.k, cache.v: [B, nKV, width + longest_reply, Hs]
    B, T, D = x.shape  # B rows, and each reads T new columns
    end = start + T
    columns = torch.arange(start, end)

    # Position in the request's own text: in request B, "I" is in
    # column 3, but at position 0.
    positions = columns - pads[:, None]     # [B, T]
    q, k, v = make_qkv(x, positions)
    # q: [B, nH, T, Hs]    k, v: [B, nKV, T, Hs]
    cache.k[:, :, start:end] = k            # same columns in every row
    cache.v[:, :, start:end] = v

    # Which cached columns may each new token look at?
    # Look at everything up to yourself, except padding,
    # and always at yourself.
    cached = torch.arange(end)
    earlier = cached <= columns[:, None]    # [T, end]
    padding = cached < pads[:, None, None]  # [B, 1, end]
    itself = cached == columns[:, None]     # [T, end]
    allowed = (earlier & ~padding) | itself  # [B, T, end]
    keys = cache.k[:, :, :end]  # [B, nKV, end, Hs]
    values = cache.v[:, :, :end]
    return attend(q, keys, values, allowed)
```

<div class="impl-sub">Common pitfalls</div>

- **Every token has to look at something.** Everything to the left of a padding token is padding too. If all of it is hidden, attention divides by zero, and the invalid numbers spread to the rest of the row. So we let each token look at `itself`.

</details>

Full code: [`static_batch.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/engines/static_batch.py#L49) and [`llama.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/model/llama.py#L134)

<div class="gpu-stat"><span class="stat-tag">v2 · H100</span><span><strong>99 tokens/s</strong> with 8 rows, 1.5× v1. With 16 rows, batches with long prompts ran out of GPU memory.</span></div>

## v3 · Continuous Batching

<p class="sec-sub">When a request finishes, give its row to the next one right away.</p>

v2 checks the queue only when a whole batch has finished. [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) (Yu et al., 2022) proposed to check it after every pass, which is called **continuous batching**. The server repeats the following round:

1. **Admit:** move requests from the queue into the free rows.
2. **Prefill:** one pass reads the whole prompts of the new requests, and produces the first token of each. If nobody joined, there is no prefill in this round.
3. **Decode:** one pass reads the last token of every running request, and produces the next token of each.

A request that has all its tokens leaves at the end of the pass, and its row is free for the next round.

Requests now join at different times, so the rows can’t share their columns any more. Each row keeps its own place in the cache, and every prompt starts in the first column of its row. When several prompts are read together, the padding goes on the **right**, where the replies overwrite it.

The diagram shows the cache again, one pass per step. The same seven requests arrive, and E takes C’s row as soon as C finishes:

<iframe class="viz-frame" src="assets/llm-serving/#v3" title="v3 · Continuous Batching: step-through diagram" loading="lazy" style="height:613px"></iframe>

<details class="impl-box">
<summary class="impl-title">How to build v3</summary>

Each request now also counts how many tokens of its text are in the cache, `cached`. It starts at 0. The rest, `text[cached:]`, still has to be read. In prefill this is the whole prompt, and in decode only the last token, so both can use the same `step`.

<div class="impl-sub">Continuous batching loop</div>

`running` lists the requests that have a row. `ROWS` is 8, as in v2, and `MAX_LENGTH` is 8,192 tokens.

```python
# One cache for the whole server, filled with zeros.
# cache.k, cache.v: [ROWS, nKV, MAX_LENGTH, Hs]
cache = new_cache(rows=ROWS, columns=MAX_LENGTH)
free_rows = list(range(ROWS))

def serve():
    while waiting or running:
        admit()
        newcomers = [r for r in running if r.cached == 0]
        if newcomers:
            step(newcomers)      # prefill
        if running:
            step(list(running))  # decode

def admit():
    while waiting and free_rows:
        request = waiting.popleft()
        request.row = free_rows.pop()
        running.append(request)
```

<div class="impl-sub">One pass, with right padding</div>

```python
def step(batch):
    unread = [r.text[r.cached:] for r in batch]
    # Right padding, so that all prompts start in column 0:
    #   A:  The   sky   is    so    very  blue
    #   B:  I     like  tea   PAD   PAD   PAD
    width = max(len(u) for u in unread)
    tokens = [u + [PAD] * (width - len(u)) for u in unread]

    rows = torch.tensor([r.row for r in batch])
    starts = torch.tensor([r.cached for r in batch])
    scores = model(tokens, rows, starts, cache)

    for request, new, logits in zip(batch, unread, scores):
        request.cached = len(request.text)
        last = logits[len(new) - 1]  # after its last real token
        request.emit(argmax(last))   # also adds the token to text
        if request.done:
            running.remove(request)
            free_rows.append(request.row)
```

In v2 all rows shared one `start`, so the prompts had to end in the same column. Here each row has its own, so they can all start in column 0. The padding is on the right, where the reply simply writes over it. `model` is v2’s, and passes `rows` and `starts` on to `attention`.

<div class="impl-sub">Attention with one row per request</div>

```python
def attention(x, rows, starts, cache):
    # cache.k, cache.v: [ROWS, nKV, MAX_LENGTH, Hs]
    B, T, D = x.shape  # B requests, and each reads T new tokens
    # A token's position is its column. Each row counts from its start.
    columns = starts[:, None] + torch.arange(T)  # [B, T]
    q, k, v = make_qkv(x, columns)
    # q: [B, nH, T, Hs]    k, v: [B, nKV, T, Hs]

    if starts.max() == 0:
        # Prefill: every prompt starts in column 0. This saves the
        # padding too, but the reply will overwrite it.
        cache.k[rows, :, :T] = k
        cache.v[rows, :, :T] = v
    else:
        # Decode: T is 1. Each new token is saved in its row's next
        # column. In the example: rows [0, 1], starts [6, 3].
        cache.k[rows, :, starts] = k[:, :, 0]  # [B, nKV, Hs]
        cache.v[rows, :, starts] = v[:, :, 0]

    # A token may look at its own column and everything before it. In
    # request B, the one in column 3 doesn't see the padding after it.
    end = columns.max() + 1
    allowed = torch.arange(end) <= columns[:, :, None]  # [B, T, end]
    keys = cache.k[rows, :, :end]  # [B, nKV, end, Hs]
    values = cache.v[rows, :, :end]
    return attend(q, keys, values, allowed)
```

<div class="impl-sub">Common pitfalls</div>

- **Old data can stay in the cache, but invalid numbers can’t.** Whatever is to the right of a row’s text gets a weight of 0 from `allowed`. But 0 times NaN is still NaN, so fill the cache with zeros once at the start.

</details>

Full code: [`continuous_batch.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/engines/continuous_batch.py#L79) and [`llama.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/model/llama.py#L276)

<div class="gpu-stat"><span class="stat-tag">v3 · H100</span><span><strong>188 tokens/s</strong> with the same 8 rows, 1.9× v2. With 16 rows, it reaches 214. The other users wait in the queue, so the median TTFT is 113 seconds.</span></div>

### KV Cache Memory Usage

Why not use 128 rows? The reason is the size of the cache. For every token, each of the 32 layers stores a key and a value for each of its 8 key/value heads, with 128 numbers each:

<div class="factors" role="img" aria-label="2 times 8 times 128 numbers times 2 bytes times 32 layers equals 128 kibibytes per token">
<span><b>2</b>key + value</span><i>×</i><span><b>8</b>heads</span><i>×</i><span><b>128</b>numbers</span><i>×</i><span><b>2</b>bytes</span><i>×</i><span><b>32</b>layers</span><i>=</i><span class="total"><b>128 KiB</b>per token</span>
</div>

v3’s rows are reused by later requests, and it can’t know how long those will be. So it reserves room for 8,192 tokens per row, the longest text we allow. That is **1 GiB per request**, even for a three-word question. For 128 users it would take 128 GiB, and the GPU has 80 GB.

## v4 · Paged KV Cache

<p class="sec-sub">Allocate memory in small pages, only when a request needs them.</p>

Operating systems solved this problem for programs long ago with paging, and [PagedAttention](https://arxiv.org/abs/2309.06180) (Kwon et al., 2023) applied the idea to LLM serving. We divide the cache memory into small **pages** of equal size, 16 tokens each. A request gets one page, and another when that is full. When it finishes, its pages go back to the shared pool.

A request’s pages can be anywhere in memory, so it keeps a list of them in reading order, its **page table**. Finding a token takes one division: position 37 is on the request’s page 37 // 16 = 2, in slot 37 % 16 = 5.

Since nothing is reserved up front, memory can run out in the middle of a reply. In that case v4 pauses the newest request, which is called **preemption**. It keeps the request’s text, discards its keys and values, and gives its pages to the others. When there is room again, one prefill pass over the saved text rebuilds the cache, and the reply continues. The user sees a delay, but no text is lost or repeated.

The diagram uses 6 pages of 4 tokens. Click a token to see how its place is computed, or a request to see its pages in order. There are two steps to look for: in **round 3**, A’s next page is not next to its others, and in **round 11**, memory runs out.

<iframe class="viz-frame" src="assets/llm-serving/#v4" title="v4 · Paged KV Cache: step-through diagram" loading="lazy" style="height:603px"></iframe>

<details class="impl-box">
<summary class="impl-title">How to build v4</summary>

Instead of a row, each request has a list of `pages`, empty at first. `free_pages` is a queue that starts with all pages. `PAGE_SIZE` is 16 tokens, and `MAX_BATCH`, the most requests that may run at once, is 128.

<div class="impl-sub">Continuous batching loop</div>

```python
def serve():
    while waiting or running:
        admit()
        newcomers = [r for r in running if r.cached == 0]
        if newcomers:
            step(newcomers)      # prefill
        make_room()              # new in v4
        if running:
            step(list(running))  # decode

def step(batch):
    scores = model(batch)  # one row of scores per request
    for request, row in zip(batch, scores):
        request.cached = len(request.text)
        request.emit(argmax(row))  # also adds the token to text
        if request.done:
            running.remove(request)
            release(request)     # new in v4
```

This is v3’s loop with two changes: it calls `make_room` before each decode, and a finished request calls `release` to give its pages back.

<div class="impl-sub">Admission and preemption</div>

```python
def admit():
    # Start a request only if there are pages for its whole text.
    while waiting and len(running) < MAX_BATCH:
        if not grow(waiting[0], len(waiting[0].text)):
            break
        running.append(waiting.popleft())

def make_room():
    # Before each decode. If memory is full, pause the newest request
    # and try again.
    while not room_for_all():
        pause(running[-1])

def room_for_all():
    # Each request needs a slot for the token it reads next.
    for request in running:  # oldest first
        if not grow(request, len(request.text)):
            return False
    return True

def pause(request):
    running.remove(request)
    release(request)
    request.cached = 0  # so prefill reads the whole text again
    waiting.append(request)
```

<div class="impl-sub">Page allocation</div>

```python
def grow(request, length):
    # Give the request enough pages to hold `length` tokens.
    needed = ceil(length / PAGE_SIZE) - len(request.pages)
    if needed > len(free_pages):
        return False
    for _ in range(needed):
        request.pages.append(free_pages.popleft())
    return True

def release(request):
    free_pages.extend(request.pages)
    request.pages = []
```

<div class="impl-sub">Forward pass without padding</div>

```python
def pack(batch):
    # The new tokens of all requests, end to end.
    tokens = []
    last = []  # where each request's last token is
    for request in batch:
        length = len(request.text)
        tokens += request.text[request.cached:length]
        last.append(len(tokens) - 1)
    return tokens, last

def model(batch):
    tokens, last = pack(batch)
    x = embed(tokens)  # [1, T, D], T counts all requests' tokens
    for layer in range(LAYERS):
        x = x + o_proj(attention(norm(x), batch, pool[layer]))
        x = x + mlp(norm(x))
    x = x[:, last]              # one row per request
    return unembed(norm(x))[0]  # [len(batch), vocab_size]
```

There is no padding any more. This works because attention is the only step where tokens look at each other. All other steps treat each token on its own, so the tokens of all requests can go through them end to end.

<div class="impl-sub">Attention over pages</div>

```python
def find(request, position):
    return request.pages[position // PAGE_SIZE], position % PAGE_SIZE

def attention(x, batch, pool):
    # x: [1, T, D], the new tokens of all requests, end to end
    # pool.k, pool.v: [pages, nKV, PAGE_SIZE, Hs]
    positions = [torch.arange(r.cached, len(r.text)) for r in batch]
    q, k, v = make_qkv(x, torch.cat(positions))  # all at once
    # q: [1, nH, T, Hs]    k, v: [1, nKV, T, Hs]

    # The rest is not batched. If A has 4 new tokens and B has 2,
    # then T is 6. A gets tokens 0 to 3, and B gets 4 and 5.
    outputs = []
    start = 0
    for request in batch:
        end = start + len(request.text) - request.cached
        outputs.append(attention_one(
            q[:, :, start:end], k[:, :, start:end], v[:, :, start:end],
            request, pool))
        start = end
    return torch.cat(outputs, dim=1)  # [1, T, D]

def attention_one(q, k, v, request, pool):
    # q, k, v: as above, but T counts only this request's new tokens
    for i in range(k.shape[2]):
        page, slot = find(request, request.cached + i)
        pool.k[page, :, slot] = k[0, :, i]  # [nKV, Hs]
        pool.v[page, :, slot] = v[0, :, i]

    # Copy the request's pages into one long row. This is slow!
    keys = torch.cat([pool.k[page] for page in request.pages], dim=1)
    values = torch.cat([pool.v[page] for page in request.pages], dim=1)
    # Leave out the empty slots at the end: [1, nKV, length, Hs]
    length = len(request.text)
    keys = keys[None, :, :length]
    values = values[None, :, :length]
    return attend(q, keys, values)  # causal, as in v1
```

<div class="impl-sub">Common pitfalls</div>

- **Refuse requests that can never fit.** A request that needs more pages than there are in total pauses itself and can never start again. So check its longest possible length when it arrives.

</details>

To see how much memory this saves, we take the first full batch of eight requests that v2 served in the benchmark. v3 and v4 served the same eight requests. Each bar shows the memory reserved for one of them:

<figure class="chart-card" aria-label="Memory reserved for the same eight requests under v2, v3 and v4">
<div class="viz-legend"><span class="viz-legend-item"><span class="viz-swatch fill-used"></span>holds keys and values</span><span class="viz-legend-item"><span class="viz-swatch fill-empty"></span>reserved but empty</span></div>
<div class="occ"><div class="occ-head"><b>v2, padded batch</b><span>55% in use, 2.89 GiB reserved</span></div><div class="occ-bar" style="width:36.15%"><i style="width:52.45%;margin-left:40.49%"></i></div><div class="occ-bar" style="width:36.15%"><i style="width:47.28%;margin-left:50.86%"></i></div><div class="occ-bar" style="width:36.15%"><i style="width:100.00%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:36.15%"><i style="width:42.38%;margin-left:54.58%"></i></div><div class="occ-bar" style="width:36.15%"><i style="width:36.37%;margin-left:57.41%"></i></div><div class="occ-bar" style="width:36.15%"><i style="width:76.39%;margin-left:19.12%"></i></div><div class="occ-bar" style="width:36.15%"><i style="width:40.73%;margin-left:57.04%"></i></div><div class="occ-bar" style="width:36.15%"><i style="width:40.53%;margin-left:56.20%"></i></div></div><div class="occ"><div class="occ-head"><b>v3, one full row each</b><span>20% in use, 8.00 GiB reserved</span></div><div class="occ-bar" style="width:100.00%"><i style="width:18.96%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:100.00%"><i style="width:17.09%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:100.00%"><i style="width:36.15%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:100.00%"><i style="width:15.32%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:100.00%"><i style="width:13.15%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:100.00%"><i style="width:27.61%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:100.00%"><i style="width:14.72%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:100.00%"><i style="width:14.65%;margin-left:0.00%"></i></div></div><div class="occ"><div class="occ-head"><b>v4, pages of 16 tokens</b><span>99% in use, 1.59 GiB reserved</span></div><div class="occ-bar" style="width:19.14%"><i style="width:99.04%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:17.19%"><i style="width:99.43%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:36.33%"><i style="width:99.50%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:15.43%"><i style="width:99.29%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:13.28%"><i style="width:98.99%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:27.73%"><i style="width:99.56%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:14.84%"><i style="width:99.18%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:14.65%"><i style="width:100.00%;margin-left:0.00%"></i></div></div><div class="axis"><span>0</span><span>2,048</span><span>4,096</span><span>6,144</span><span>8,192</span></div>
<figcaption>Fig 3. KV cache memory reserved for eight requests from the H100 runs. The length of a bar is the number of token slots, from 0 to 8,192. With pages of 16 tokens, a request leaves at most 15 slots empty, on its last page.</figcaption>
</figure>

With 128 users, v4 used at most **24.5 GiB** of KV cache during the whole run. v3’s layout would reserve 128 GiB.

Full code: [`pages.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/paged/pages.py#L53) and [`scheduler.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/paged/scheduler.py#L294)

<div class="gpu-stat"><span class="stat-tag">v4 · H100</span><span><strong>207 tokens/s</strong>, close to v3, but all 128 users are now served at once. The median TTFT falls from 113 to 0.7 seconds. Each token takes 612 ms, though, so the replies are very slow.</span></div>

## v5 · Paged Attention

<p class="sec-sub">Read the pages where they are, for all requests at once.</p>

v4 runs 128 requests together, so why isn’t it faster? Its attention has two problems:

1. **It copies.** PyTorch’s built-in attention needs each request’s keys and values in one contiguous row. So the last lines of `attention_one` copy all the pages of a request into a temporary row, in every layer, for every single token.
2. **It isn’t batched.** `attention_one` handles one request at a time. With 128 requests and 32 layers, it runs 4,096 times in every pass. The CPU has to start the GPU’s work for each run separately, which takes time even when there is little to compute.

A GPU program that understands page tables solves both. It reads the pages where they are, and one call per layer handles all requests. (Programs that run on the GPU are called **kernels**.) [FlashInfer](https://arxiv.org/abs/2501.01005) (Ye et al., 2025) is a library of such kernels for attention. We pass it the pages, and a short list of which page belongs to which request.

<iframe class="viz-frame" src="assets/llm-serving/#v5" title="v5 · Paged Attention: step-through diagram" loading="lazy" style="height:443px"></iframe>

The list covers the whole batch at once. For the diagram’s two requests, each about to read one token, it looks like this (pages of 4 tokens):

<div class="table-container">
<table>
<thead><tr><th>List</th><th>Value</th><th>Meaning</th></tr></thead>
<tbody>
<tr><td><code>pages</code></td><td><code>[0, 1, 4, 2, 3]</code></td><td>A’s pages, then B’s</td></tr>
<tr><td><code>starts</code></td><td><code>[0, 3, 5]</code></td><td>A’s part is 0 to 3, B’s is 3 to 5</td></tr>
<tr><td><code>last_fill</code></td><td><code>[1, 2]</code></td><td>Slots in use on each one’s last page</td></tr>
<tr><td><code>owner</code></td><td><code>[0, 1]</code></td><td>Request that each new token belongs to</td></tr>
</tbody>
</table>
</div>

<details class="impl-box">
<summary class="impl-title">How to build v5</summary>

<div class="impl-sub">One round</div>

```python
serve()                             # same as v4
    admit()                         # same as v4
    step(newcomers)                 # same as v4, prefill
        model(batch)                # changed
            pack(batch)             # same as v4
            list_pages(batch)       # new
            find_places(batch)      # new
            attention(...)          # changed, in every layer
                paged_attend(...)   # new
                    paged_kernel()  # new, runs on the GPU
    make_room()                     # same as v4
    step(running)                   # same as v4, decode
```

A function calls the ones indented below it. The loop hasn’t changed: a prefill pass for new requests, then a decode pass for all running ones. What’s new is inside `model`. Functions marked “same as v4” are not repeated here.

<div class="impl-sub">Forward pass</div>

```python
def model(batch):
    tokens, last = pack(batch)
    page_lists = list_pages(batch)          # new in v5
    positions, places = find_places(batch)  # new in v5
    x = embed(tokens)  # [1, T, D]
    for layer in range(LAYERS):
        y = attention(norm(x), positions, places, pool[layer],
                      page_lists)
        x = x + o_proj(y)
        x = x + mlp(norm(x))
    x = x[:, last]              # one row per request
    return unembed(norm(x))[0]  # [len(batch), vocab_size]
```

<div class="impl-sub">Page lists</div>

```python
def list_pages(batch):
    # Once per pass. The table above shows an example.
    pages, last_fill, owner = [], [], []
    starts = [0]  # the first request's pages start at 0
    for request in batch:
        length = len(request.text)  # includes the tokens of this pass
        used = ceil(length / PAGE_SIZE)
        pages += request.pages[:used]
        starts.append(len(pages))
        # All pages before the last one are full.
        last_fill.append(length - (used - 1) * PAGE_SIZE)
        number = len(last_fill) - 1  # of this request: 0, 1, 2, ...
        owner += [number] * (length - request.cached)
    return pages, starts, last_fill, owner
```

<div class="impl-sub">Where to save the new tokens</div>

```python
def find_places(batch):
    # Also once per pass. In the table's example, A's new token is at
    # position 8, so it goes to page 4, slot 0. B's is at position 5,
    # so it goes to page 3, slot 1.
    positions, write_pages, write_slots = [], [], []
    for request in batch:
        length = len(request.text)
        for position in range(request.cached, length):
            positions.append(position)
            write_pages.append(request.pages[position // PAGE_SIZE])
            write_slots.append(position % PAGE_SIZE)
    places = write_pages, write_slots
    return positions, places
```

<div class="impl-sub">Paged attention</div>

```python
def attention(x, positions, places, pool, page_lists):
    # x: [1, T, D], the new tokens of all requests, end to end
    # pool.k, pool.v: [pages, nKV, PAGE_SIZE, Hs]
    q, k, v = make_qkv(x, positions)
    # q: [1, nH, T, Hs]    k, v: [1, nKV, T, Hs]

    # Save each new token in its page and slot.
    write_pages, write_slots = places  # [4, 3] and [0, 1]
    pool.k[write_pages, :, write_slots] = k[0].transpose(0, 1)
    pool.v[write_pages, :, write_slots] = v[0].transpose(0, 1)
    # Both sides are [T, nKV, Hs]: one entry per new token.

    # One call for all requests, and nothing is copied.
    return paged_attend(q, positions, pool, page_lists)
```

`paged_attend` stands for the FlashInfer kernel: `BatchPrefillWithPagedKVCacheWrapper` for prompts, and `BatchDecodeWithPagedKVCacheWrapper` when each request reads one token. The first one needs `causal=True`, which turns on the causal mask shown below.

<div class="impl-sub">Inside the kernel</div>

```python
def paged_attend(q, positions, pool, page_lists):
    # q: [1, nH, T, Hs]
    T = q.shape[2]
    out = torch.empty(T, nH, Hs)

    # No loop over tokens or heads. The GPU gets a grid of T * nH
    # blocks, and runs as many at once as it can, in any order.
    launch(paged_kernel, grid=(T, nH),
           args=(q, positions, pool, page_lists, out))
    return out.reshape(1, T, D)  # join the heads

def paged_kernel(t, h, q, positions, pool, page_lists, out):
    # One block of GPU threads: new token t, query head h.
    # Prefill, with prompts of 6 and 3 tokens:
    #   owner     = [0, 0, 0, 0, 0, 0, 1, 1, 1]
    #   positions = [0, 1, 2, 3, 4, 5, 0, 1, 2]
    # Decode, in the table's example:
    #   owner     = [0, 1]
    #   positions = [8, 5]
    pages, starts, last_fill, owner = page_lists
    i = owner[t]              # the request that this token belongs to
    position = positions[t]
    shared_by = nH // nKV     # 32 // 8 = 4 query heads per kv head
    kv_head = h // shared_by  # heads 0-3 use 0, heads 4-7 use 1
    query = load(q[0, h, t])  # [Hs]
    output, total = 0, 0

    # Go through this request's pages, wherever they are.
    for n in range(starts[i], starts[i + 1]):
        is_last = n == starts[i + 1] - 1
        filled = last_fill[i] if is_last else PAGE_SIZE
        keys = load(pool.k[pages[n], kv_head, :filled])
        values = load(pool.v[pages[n], kv_head, :filled])
        scores = query @ keys.T / sqrt(Hs)  # [filled]

        # Causal mask: hide the tokens after this one. In decode
        # there are none, so this changes nothing.
        first = (n - starts[i]) * PAGE_SIZE  # position of slot 0
        key_positions = first + torch.arange(filled)
        scores[key_positions > position] = -inf

        weights = exp(scores)  # exp(-inf) = 0
        output += weights @ values
        total += weights.sum()

    out[t, h] = output / total  # same result as softmax
```

This is a sketch in the style of CUDA. `launch` runs `paged_kernel` once for every cell of the grid, each on its own block of GPU threads. `load` copies data into the block’s own small, fast memory. Attention is a weighted average, so a block can add it up page by page, wherever the pages are.

FlashInfer has two kernels, one [for prompts](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6/include/flashinfer/attention/prefill.cuh#L4280) and one [for decode](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6/include/flashinfer/attention/decode.cuh#L409), which leaves out the causal mask. Each of their blocks does more than one here: several new tokens in prefill, and four query heads in decode.

</details>

The kernel also uses less memory for long prompts, because it never writes out the full table of attention scores. [FlashAttention](https://arxiv.org/abs/2205.14135) (Dao et al., 2022) explains how. We tested one prompt of 7,168 tokens next to a cache of 55 GiB: v4 ran out of memory, and v5 peaked at 71.2 GiB.

Full code: [`paged_attention.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/kernels/paged_attention.py#L104)

<div class="gpu-stat"><span class="stat-tag">v5 · H100</span><span><strong>1,333 tokens/s</strong>, 6.5× v4. The time per token falls from 612 to 95 ms.</span></div>

## v6 · Chunked Prefill and Mixed Batching

<p class="sec-sub">Read long prompts in pieces, so that other replies don’t stall.</p>

In v5, new prompts get a pass of their own, and every request in the middle of a reply has to wait for it. For long prompts this is a visible pause. The longest gap between two tokens of a reply was 2.1 seconds in v5’s run.

[Sarathi](https://arxiv.org/abs/2308.16369) (Agrawal et al., 2023) proposed a solution. Each pass gets a **token budget**. First, every request in the middle of a reply gets its one token. The rest of the budget goes to the waiting prompts, which are read in pieces over several passes (**chunked prefill**). A pass that contains both replies and pieces of prompts is called a **mixed batch**.

<iframe class="viz-frame" src="assets/llm-serving/#v6" title="v6 · Chunked Prefill and Mixed Batching: step-through diagram" loading="lazy" style="height:464px"></iframe>

<details class="impl-box">
<summary class="impl-title">How to build v6</summary>

<div class="impl-sub">One round</div>

```python
serve()                         # changed
    admit()                     # changed
    make_room()                 # same as v4
    plan_round()                # new
    step(plan)                  # changed, prefill and decode together
        model(plan)             # same as v5
            pack(plan)          # changed, two lines
            list_pages(plan)    # changed, two lines
            find_places(plan)   # changed, two lines
            attention(...)      # same as v5
```

In v5, `step` ran twice per round. Now it runs once, for prompts and replies together.

<div class="impl-sub">Loop with mixed batches</div>

```python
def serve():
    while waiting or running:
        admit()
        make_room()  # also gives new requests their pages
        plan = plan_round()
        step(plan)

def admit():
    # New requests join right away, without a pass of their own.
    while waiting and len(running) < MAX_BATCH:
        running.append(waiting.popleft())

def step(plan):
    scores = model(plan)  # one row of scores per request
    for (request, count), row in zip(plan, scores):
        request.cached += count
        if request.cached < len(request.text):
            continue  # more of the prompt to read, nothing to say yet
        request.emit(argmax(row))
        if request.done:
            running.remove(request)
            release(request)
```

<div class="impl-sub">Scheduling with a token budget</div>

```python
def plan_round():
    # Decide how many tokens each request reads in this pass.
    # One unread token: in the middle of a reply, or the very end of
    # a prompt. More: still reading a prompt.
    replies = [r for r in running if len(r.text) - r.cached == 1]
    prompts = [r for r in running if len(r.text) - r.cached > 1]

    plan = []
    budget = TOKEN_BUDGET  # 8,192 in our benchmark
    for request in replies + prompts:  # replies go first
        count = min(len(request.text) - request.cached, budget)
        if count > 0:
            plan.append((request, count))
            budget -= count
    return plan
```

The plan is a list of pairs: a request, and the number of tokens it reads in this pass, `count`. `pack`, `list_pages` and `find_places` now get the plan instead of the batch, and two of their lines change:

```python
for request, count in plan:          # was: for request in batch
    length = request.cached + count  # was: len(request.text)
```

The kernels are the same as in v5. `paged_kernel` can handle a mixed batch in one call. For that, our server calls FlashInfer twice in every layer: the prefill kernel for the pieces of prompts, and the decode kernel for the replies.

</details>

The budget is a trade-off. With a small budget the gaps are short, but a prompt is spread over more passes, so its first token comes later. A large budget does the opposite. To isolate the effect, we ran a smaller test with 32 users and a budget of 512 tokens for 60 seconds:

<div class="table-container">
<table>
<thead><tr><th>Prefill</th><th class="num">Longest pause in<br>a typical reply, ms</th><th class="num">Gap between<br>tokens, p99, ms</th><th class="num">Median<br>TTFT, ms</th><th class="num">Throughput,<br>tokens/s</th></tr></thead>
<tbody>
<tr><td>Whole prompts (v5)</td><td class="num">144</td><td class="num">110</td><td class="num"><strong>75</strong></td><td class="num">878</td></tr>
<tr><td>Chunked, in separate passes</td><td class="num">80</td><td class="num">61</td><td class="num">190</td><td class="num">792</td></tr>
<tr><td>Chunked, in mixed batches (v6)</td><td class="num"><strong>49</strong></td><td class="num"><strong>47</strong></td><td class="num">172</td><td class="num"><strong>924</strong></td></tr>
</tbody>
</table>
</div>

Here p99 means that 99% of the gaps are shorter. We can see that both parts are needed: chunking alone shortens the pauses but costs throughput, and mixed batches win it back. In the benchmark with 128 users the budget is 8,192 tokens, which leaves room for almost any single prompt in one pass.

Full code: [`scheduler.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/paged/scheduler.py#L352)

<div class="gpu-stat"><span class="stat-tag">v6 · H100</span><span><strong>1,350 tokens/s</strong>, about the same as v5. The longest gap falls from 2.1 to 1.1 seconds.</span></div>

## v6b · Prefill–Decode Disaggregation (Side Experiment)

<p class="sec-sub">Run prefill and decode on separate GPUs.</p>

Another way to keep prompts from delaying replies is to separate them completely. [Splitwise](https://arxiv.org/abs/2311.18677) (Patel et al., 2024) and [DistServe](https://arxiv.org/abs/2401.09670) (Zhong et al., 2024) run prefill and decode on different GPUs, which is called **disaggregation**. Both GPUs hold the full model. The drawback is that the decode GPU can’t start until the prompt’s keys and values have been copied over to it.

<iframe class="viz-frame" src="assets/llm-serving/#v6b" title="v6b · Prefill–Decode Disaggregation: step-through diagram" loading="lazy" style="height:464px"></iframe>

For the median prompt (1,162 tokens, 73 pages), that copy is 146 MiB.

<details class="impl-box">
<summary class="impl-title">How to build v6b</summary>

Each GPU has its own copy of the model and its own pool of pages. The loop and `step` are v6’s, but the plan is split in two: one GPU reads the prompts, and the other one generates the replies. The pass that reads the last piece of a prompt also produces the first token of the reply. Then the request changes sides:

```python
def step_both(plan):
    # v6's loop calls this in place of `step`.
    prompts, replies = [], []
    for request, count in plan:
        if request.cached == 0:  # new, or paused
            request.moved = False
        half = replies if request.moved else prompts
        half.append((request, count))
    finished = [r for r, n in prompts if r.cached + n == len(r.text)]

    # Each GPU runs v6's `step`, with its own model and pages.
    run_at_the_same_time(
        lambda: step(prompts, prefill_pool),
        lambda: step(replies, decode_pool))
    for request in finished:
        hand_over(request)
        request.moved = True

def hand_over(request):
    # source.k, target.k: [pages, nKV, PAGE_SIZE, Hs]
    for source, target in zip(prefill_pool, decode_pool):  # per layer
        target.k[request.pages] = source.k[request.pages].to(decode_gpu)
        target.v[request.pages] = source.v[request.pages].to(decode_gpu)
```

<div class="impl-sub">Common pitfalls</div>

- **Allocate pages for both GPUs together,** so that page 5 on one matches page 5 on the other.

</details>

Full code: [`disaggregated.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/paged/disaggregated.py#L115)

<div class="gpu-stat"><span class="stat-tag">v6b · 2 × H100</span><span><strong>1,211 tokens/s</strong> on two GPUs. Two ordinary v6 servers, each with one GPU and half of the users, reach <strong>2,248</strong>.</span></div>

With disaggregation, each GPU was busy for less than 30% of the time, compared with about 57% for the two ordinary servers. A single engine process drives both GPUs, the prefill GPU has nothing to do between arrivals, and the copies take time. The split makes more sense in a large cluster, where the number of GPUs for each phase can be chosen to match the load. We go back to one GPU.

## v7 · Kernel Fusion and CUDA Graphs

<p class="sec-sub">Give the GPU fewer and larger pieces of work.</p>

The CPU runs our Python code, and for every operation it tells the GPU to start a kernel. With 128 requests, one decode pass in v5 starts **1,609 kernels**. Each start costs CPU time. Each small kernel also fetches its input from GPU memory and writes its result back, only for the next one to fetch it again.

v7 reduces this cost in three ways:

1. **Packed projections:** do several multiplications in one.
2. **Kernel fusion:** join small steps into one kernel.
3. **CUDA graphs:** record the whole pass, so that it can be started with a single call.

<iframe class="viz-frame" src="assets/llm-serving/#v7" title="v7 · Kernel Fusion and CUDA Graphs: step-through diagram" loading="lazy" style="height:497px"></iframe>

<details class="impl-box">
<summary class="impl-title">How to build v7</summary>

<div class="impl-sub">One round</div>

```python
serve()                             # same as v6
    admit()                         # same as v6
    make_room()                     # same as v4
    plan_round()                    # same as v6
    step(plan)                      # same as v6
        model(plan)                 # changed
            decode(plan)            # new, if all requests read 1 token
                prepare(plan)       # new, v6's lists, put on the GPU
                record(inputs)      # new, once per batch size
                    run_layers()    # new, the GPU part
            run_layers()            # new, if there are prompts to read
                attention(...)      # same as v5
                    make_qkv(...)   # changed
                        project(x)  # new
                add_and_norm()      # new
```

The loop is still v6’s. `model` is now split in two parts, because only the GPU part can be recorded:

```python
def model(plan):
    if all(count == 1 for request, count in plan):
        return decode(plan)           # recorded, see step 3
    return run_layers(prepare(plan))  # also reads prompts

def prepare(plan):
    # The CPU part: nine lists of numbers, copied to the GPU.
    tokens, last = pack(plan)
    positions, places = find_places(plan)
    pages, starts, last_fill, owner = list_pages(plan)
    # Always the same length, so that the pass can be recorded.
    # MAX_PAGES is enough for the longest text.
    pages = pages + [0] * (MAX_PAGES * len(plan) - len(pages))
    lists = [tokens, last, positions, *places,
             pages, starts, last_fill, owner]
    return [torch.tensor(numbers, device=GPU) for numbers in lists]
```

<div class="impl-sub">1. Packed QKV projection</div>

Queries, keys and values are the same input multiplied by three weight matrices. If we stack the matrices, one multiplication computes all three.

```python
# Once, when the model loads.
# W_q: [nH * Hs, D]    W_k, W_v: [nKV * Hs, D]
W_qkv = torch.cat([W_q, W_k, W_v])
sizes = [len(W_q), len(W_k), len(W_v)]

def project(x):
    # x: [1, T, D]. The results are not cut into heads yet:
    # q: [1, T, nH * Hs]    k, v: [1, T, nKV * Hs]
    return linear(x, W_qkv).split(sizes, dim=-1)
```

`make_qkv` now calls `project`. It cuts the results into heads and adds the positions, as before.

<div class="impl-sub">2. Kernel fusion</div>

In v5’s `model`, every `x = x + …` is followed by the `norm` of the next line. We join the two:

```python
def add_and_norm(x, change):
    x = x + change
    size = torch.sqrt((x * x).mean(-1, keepdim=True) + EPS)
    return x, x / size * scale  # `scale`: learned, one per norm

def run_layers(inputs):
    # The GPU part: v5's layers. y is always norm(x).
    tokens, last, positions, *places = inputs[:5]
    page_lists = inputs[5:]
    x = embed(tokens)
    y = norm(x)
    for layer in range(LAYERS):
        change = attention(y, positions, places, pool[layer],
                           page_lists)
        x, y = add_and_norm(x, o_proj(change))
        x, y = add_and_norm(x, mlp(y))
    return unembed(y[:, last])[0]  # [len(plan), vocab_size]
```

As written, each operation in `add_and_norm` starts its own kernel. FlashInfer offers all of them as one, `fused_add_rmsnorm`.

<div class="impl-sub">3. CUDA graphs</div>

A recording repeats the exact same kernels on the exact same memory addresses. So the inputs have to stay in one place, and we need one recording per batch size. We keep 13 sizes, from 1 to 128, and round up. Passes that also read prompts are not recorded.

```python
recordings = {}  # one per batch size

def decode(plan):
    # 5 requests use the size-8 recording, with 3 filler rows.
    size = min(s for s in SIZES if s >= len(plan))
    inputs = prepare(plan + [(FILLER, 1)] * (size - len(plan)))
    if size not in recordings:
        recordings[size] = record(inputs)
    fixed, graph, scores = recordings[size]
    for old, new in zip(fixed, inputs):
        old.copy_(new)  # new data, same addresses
    graph.replay()      # one call runs the pass and fills `scores`
    return scores[:len(plan)]

def record(inputs):
    fixed = [t.clone() for t in inputs]  # memory that never moves
    run_layers(fixed)               # a first run, to set everything up
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scores = run_layers(fixed)  # recorded, not run: no values yet
    return fixed, graph, scores
```

<div class="impl-sub">Common pitfalls</div>

- **Give filler rows a page of their own.** They write keys and values like every other row, and must not overwrite those of a real request.

</details>

Fused kernels round numbers slightly differently. When two tokens have almost the same score, this can change which one wins, and the rest of the reply follows. Of 200 test replies on the H100, 127 of v5’s were identical to v0’s, and 114 of v7’s. The others first differ where two tokens are almost tied. This is rounding and not a bug, but it means that these kernels can’t be tested by comparing long replies word for word.

Full code: [`fused.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/kernels/fused.py) and [`decode_graphs.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/kernels/decode_graphs.py#L143)

<div class="gpu-stat"><span class="stat-tag">v7 · H100</span><span><strong>1,546 tokens/s</strong>, 14% more than v6. The first two steps cut the kernels per decode pass from 1,609 to 613, and its time from 33.8 to 29.0 ms. We measure the third after v8, below.</span></div>

**Lower bound:** How fast could a decode pass be? It has to fetch the weights (15 GB without the embedding table, as in v1) and everything cached for the 128 requests (about 199,000 tokens, or 26.1 GB). At the H100’s memory bandwidth of 3.35 TB/s, this takes at least **12.3 ms**. v7 takes more than twice as long. Much of the gap has a simple cause: between passes, the GPU is waiting for the CPU.

## v8 · Batched Sampling and CPU–GPU Overlap

<p class="sec-sub">Start the next pass first, and do the remaining CPU work while it runs.</p>

After each pass, the CPU has to pick a token for each request, check which requests are finished, turn tokens into text, and send the text. In v7 the GPU is idle during all of this. However, the next pass needs only two things: the chosen tokens, and which requests are still running.

v8 changes three things:

- **Batched sampling:** the GPU picks all 128 tokens in one step, instead of the CPU asking for them one by one.
- **CPU–GPU overlap:** the CPU starts the next pass before it sends any text, so both work at the same time.
- **Separate engine process:** the web server moves to another process, so it no longer competes with the engine for Python’s time.

<iframe class="viz-frame" src="assets/llm-serving/#v8" title="v8 · Batched Sampling and CPU–GPU Overlap: step-through diagram" loading="lazy" style="height:380px"></iframe>

<details class="impl-box">
<summary class="impl-title">How to build v8</summary>

<div class="impl-sub">One round</div>

```python
serve()                   # changed
    admit()               # same as v6
    make_room()           # same as v4
    plan_round()          # same as v6
    start_pass(plan)      # new, returns at once
        model(plan)       # same as v7
    send_all(outbox)      # new, the tokens of the pass before
    update(plan, tokens)  # new, the rest of v6's `step`
```

<div class="impl-sub">Loop with CPU–GPU overlap</div>

```python
def serve():
    outbox = []  # tokens that still have to be sent
    while waiting or running:
        admit()
        make_room()
        plan = plan_round()
        picks = start_pass(plan)
        # The GPU is busy. Now there is time to send the tokens of
        # the pass before.
        send_all(outbox)
        tokens = picks.tolist()  # the only wait for the GPU
        outbox = update(plan, tokens)
    send_all(outbox)

def send_all(outbox):
    for request, token in outbox:
        send(request, token)  # to the web server process

def start_pass(plan):
    # Only hands work to the GPU, and returns at once.
    scores = model(plan)
    return scores.argmax(dim=-1)  # the GPU picks one token per row

def update(plan, tokens):
    # Do only what the next pass needs, and send nothing yet.
    outbox = []
    for (request, count), token in zip(plan, tokens):
        request.cached += count
        if request.cached < len(request.text):
            continue  # more of the prompt to read
        request.text.append(token)
        outbox.append((request, token))
        if request.done:
            running.remove(request)
            release(request)
    return outbox
```

The work of `emit` is now split in two. `update` adds the token to `text`, because the next pass needs it. `send_all` can wait until that pass is running.

Our own server doesn’t do this everywhere yet. It follows this order in passes that also read prompts. In decode-only passes it still sends first, which costs less than 1% of the time.

<div class="impl-sub">Common pitfalls</div>

- **Send what is left at the end.** When the last request is done, the loop stops, but its last token is still in `outbox`.
- **Send only token numbers from this loop.** The web server process turns them into text.

</details>

<figure class="chart-card" aria-label="Time per decode pass from v5 to v8">
<div class="chart-title">Time per decode pass, 128 requests (ms, lower is better)</div>
<div class="hbar"><span><b>v5</b> </span><div class="hbar-track"><div class="hbar-fill" style="width:100.00%"></div><span class="hbar-limit" style="left:36.26%"></span></div><span class="hbar-val">33.8</span></div>
<div class="hbar"><span><b>+ v7</b> packed and fused kernels</span><div class="hbar-track"><div class="hbar-fill" style="width:85.80%"></div><span class="hbar-limit" style="left:36.26%"></span></div><span class="hbar-val">29.0</span></div>
<div class="hbar"><span><b>+ v8</b> less CPU work between passes</span><div class="hbar-track"><div class="hbar-fill" style="width:57.89%"></div><span class="hbar-limit" style="left:36.26%"></span></div><span class="hbar-val">19.6</span></div>
<div class="hbar"><span><b>+ v7</b> recorded passes</span><div class="hbar-track"><div class="hbar-fill" style="width:55.42%"></div><span class="hbar-limit" style="left:36.26%"></span></div><span class="hbar-val">18.8</span></div>
<figcaption>Fig 4. Time per decode pass. Each bar includes the changes above it. Recording is part of v7, but we switched it on last, to measure it without the CPU delays that v8 removes. The dashed line is the lower bound of 12.3 ms.</figcaption>
</figure>

We can see that removing the CPU work between passes saved 9.4 ms per pass, more than all of v7’s changes together (5.6 ms). The separate engine process matters even more under real traffic. In a 60-second test with 128 users, this change alone took v9 from **3,278 to 6,503 tokens/s**. The gain depends on the CPU.

<details>
<summary>Profile of one decode pass</summary>
<p>To see each part, we measured again and made the CPU and GPU wait for each other after every part. This adds time, so the totals are higher than in Fig 4.</p>
<figure class="chart-card" aria-label="Synchronized step profile comparing v5 with v7 plus v8">
<div class="viz-legend"><span class="viz-legend-item"><span class="viz-swatch fill-cpu"></span>CPU working</span><span class="viz-legend-item"><span class="viz-swatch fill-used"></span>GPU working</span><span class="viz-legend-item"><span class="viz-swatch fill-empty"></span>waiting</span></div>
<div class="prof"><div class="occ-head"><b>v5</b><span>36.6 ms</span></div><div class="prof-row"><span>CPU</span><div class="prof-track"><span class="fill-cpu" style="left:0.00%;width:11.75%">prep</span><span class="fill-cpu" style="left:11.75%;width:31.74%">start</span><span class="fill-empty" style="left:43.49%;width:23.91%">wait</span><span class="fill-cpu" style="left:67.40%;width:16.79%">pick</span><span class="fill-cpu" style="left:84.19%;width:7.21%"></span></div></div><div class="prof-row"><span>GPU</span><div class="prof-track"><span class="fill-used" style="left:11.75%;width:55.55%">one pass</span></div></div></div><div class="prof"><div class="occ-head"><b>v8, with recording</b><span>19.9 ms</span></div><div class="prof-row"><span>CPU</span><div class="prof-track"><span class="fill-cpu" style="left:0.00%;width:1.65%"></span><span class="fill-cpu" style="left:1.65%;width:2.46%"></span><span class="fill-empty" style="left:4.12%;width:41.10%">wait</span><span class="fill-cpu" style="left:45.22%;width:0.30%"></span><span class="fill-cpu" style="left:45.52%;width:4.16%"></span></div></div><div class="prof-row"><span>GPU</span><div class="prof-track"><span class="fill-used" style="left:1.65%;width:43.49%">one pass</span></div></div><div class="axis"><span>0</span><span>10</span><span>20</span><span>30</span><span>40 ms</span></div></div>
<figcaption>Fig 5. One decode pass with 128 requests, in v5 and in v8 with recording.</figcaption>
</figure>
<div class="table-container">
<table>
<thead><tr><th>CPU work in one pass</th><th class="num">v5</th><th class="num">v8, with recording</th></tr></thead>
<tbody>
<tr><td>Prepare the inputs</td><td class="num">4.7 ms</td><td class="num">0.7 ms</td></tr>
<tr><td>Start the kernels</td><td class="num">12.7 ms</td><td class="num">1.0 ms</td></tr>
<tr><td>Pick the tokens</td><td class="num">6.7 ms</td><td class="num">0.1 ms</td></tr>
<tr><td>Make text and send it</td><td class="num">2.9 ms</td><td class="num">1.7 ms</td></tr>
</tbody>
</table>
</div>
</details>

Full code: [`engine.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/paged/engine.py#L329), [`batching.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/engines/batching.py#L65) and [`sampler.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/engines/sampler.py)

<div class="gpu-stat"><span class="stat-tag">v8 · H100</span><span><strong>3,036 tokens/s</strong>, 2.0× v7. The average TPOT falls from 83 to 42 ms, below our limit of 50 ms, so the goodput rises from 0.15 to 16.7 requests/s.</span></div>

Decode is now efficient, so we turn to prefill. The best way to speed it up is to skip it.

## v9 · Hash-Based Prefix Caching

<p class="sec-sub">When two prompts start with the same text, read the shared part once.</p>

Chat prompts share a lot of text. Every conversation with an assistant starts with the same instructions, and every follow-up question includes the whole conversation so far. A token’s key and value depend only on that token and the ones before it. As a result, if two prompts start with the same text, that part of the cache is the same too, and both can use the same pages.

To find pages again, we give each full page a name. The name is a **hash**, a short code computed from the words on the page *and the name of the page before it*. So a name stands for all the text up to the end of its page. If a name matches, this page and every page before it can be shared.

The diagram uses pages of 4 tokens, and shows only two digits of each name.

<iframe class="viz-frame" src="assets/llm-serving/#v9" title="v9 · Hash-Based Prefix Caching: step-through diagram" loading="lazy" style="height:549px"></iframe>

<details class="impl-box">
<summary class="impl-title">How to build v9</summary>

`saved` maps the name of a page to the page. It is an `OrderedDict`, with the least recently used page first. `users[page]` counts who holds a page: each request that has it in its `pages`, and `saved` itself.

<div class="impl-sub">One round</div>

```python
serve()                         # same as v8
    admit()                     # changed
        reuse_prefix(request)   # new
            page_names(tokens)  # new
    make_room()                 # same as v4
        room_for_all()          # same as v4
            grow(...)           # changed
                evict()         # new
    plan_round()                # same as v6
    start_pass(plan)            # same as v8
    send_all(outbox)            # same as v8
    update(plan, tokens)        # changed
        save_pages(request)     # new
        release(request)        # changed
            let_go(page)        # new
```

<div class="impl-sub">Prefix lookup</div>

```python
def page_names(tokens):
    name = b""
    for i in range(len(tokens) // PAGE_SIZE):  # full pages only
        page_text = tokens[i * PAGE_SIZE:(i + 1) * PAGE_SIZE]
        name = hash_of(name, page_text)  # includes the name before it
        yield name

def reuse_prefix(request):
    # Go through the pages from the first one on, and stop at the
    # first name that isn't saved.
    # Leave the last token: we need the scores after it.
    for name in page_names(request.text[:-1]):
        if name not in saved:
            break
        page = saved[name]
        users[page] += 1
        request.pages.append(page)
    request.cached = len(request.pages) * PAGE_SIZE
```

<div class="impl-sub">Saving pages and LRU eviction</div>

```python
def save_pages(request):
    # A last page that is not full has no name, and zip skips it.
    names = page_names(request.text[:request.cached])
    for name, page in zip(names, request.pages):
        if name not in saved:
            saved[name] = page
            users[page] += 1

def let_go(page):
    users[page] -= 1
    if users[page] == 0:
        free_pages.append(page)

def release(request):
    # Mark its pages as just used. The first page is moved last, so
    # it will also be evicted last.
    names = list(page_names(request.text[:request.cached]))
    for name in reversed(names):
        if name in saved:
            saved.move_to_end(name)
    for page in request.pages:
        let_go(page)
    request.pages = []

def evict():
    # Free the least recently used page that no request has.
    for name, page in saved.items():
        if users[page] == 1:  # only `saved` still holds it
            del saved[name]
            let_go(page)
            return True
    return False  # all saved pages are in use
```

<div class="impl-sub">Changes to earlier functions</div>

```python
def admit():
    while waiting and len(running) < MAX_BATCH:
        request = waiting.popleft()
        reuse_prefix(request)  # new in v9
        running.append(request)

def grow(request, length):
    needed = ceil(length / PAGE_SIZE) - len(request.pages)
    while needed > len(free_pages):
        if not evict():        # new in v9
            return False
    for _ in range(needed):
        page = free_pages.popleft()
        users[page] = 1        # new in v9
        request.pages.append(page)
    return True
```

In v8’s `update`, one line is new, right after `cached` goes up:

```python
request.cached += count
save_pages(request)  # new in v9
```

<div class="impl-sub">Common pitfalls</div>

- **Evict the end of a text first.** A page can only be found through the pages before it. If the first page goes, all the others are useless.

</details>

With 128 chats that share 1,000 tokens of instructions, this saves almost 16 GiB of memory, as well as the time to read the same text 127 more times.

Full code: [`prefix_cache.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/paged/prefix_cache.py#L54)

<div class="gpu-stat"><span class="stat-tag">v9 · H100</span><span><strong>5,791 tokens/s</strong>, 1.9× v8. The cache supplies 74% of all prompt tokens, and the median TTFT falls from 141 to 67 ms.</span></div>

## v10 · Radix Tree Prefix Caching

<p class="sec-sub">Share text up to the exact token where two prompts differ.</p>

v9 shares only whole pages. If two prompts start to differ in the middle of a page, the matching tokens on that page are read again. [SGLang](https://arxiv.org/abs/2312.07104) (Zheng et al., 2024) avoids this by storing the saved text in a **radix tree**: shared beginnings are stored once, and the tree branches where texts differ. v10 uses the same kind of tree, in place of v9’s names.

The search compares single tokens and doesn’t look at pages. But the keys and values still lie in pages, since our attention kernels read them that way. So v10 then takes the pages that hold the matching tokens, and shares the full ones.

The last page often matches only in part. It can’t be shared, because the new request has to write its own tokens in the rest of it. So v10 copies the matching slots to a fresh page, which is called **copy-on-write**.

SGLang doesn’t need this: its pages hold one token by default, so there is never a part of a page to copy. We keep pages of 16 tokens, which makes the lists of pages 16 times shorter, but we have to copy. The diagram uses pages of 4 tokens, as in v9.

<iframe class="viz-frame" src="assets/llm-serving/#v10" title="v10 · Radix Tree Prefix Caching: step-through diagram" loading="lazy" style="height:621px"></iframe>

<details class="impl-box">
<summary class="impl-title">How to build v10</summary>

<div class="impl-sub">One round</div>

```python
serve()                            # same as v8
    admit()                        # same as v9
        reuse_prefix(request)      # changed
            longest_match(tokens)  # new
                count_same(a, b)   # new
            copy_slots(...)        # new
    make_room()                    # same as v4
        room_for_all()             # same as v4
            grow(...)              # same as v9
                evict()            # changed
                    all_nodes()    # new
    plan_round()                   # same as v6
    start_pass(plan)               # same as v8
    send_all(outbox)               # same as v8
    update(plan, tokens)           # changed
        save_text(tokens, pages)   # new
            split(...)             # new
        release(request)           # changed
            let_go(page)           # same as v9
```

<div class="impl-sub">Tree nodes</div>

A node holds only its own piece of `text`. But its `pages` go back to the start of the whole text, so a match can take all pages from the node where it ends.

```python
class Node:
    def __init__(self, text, pages):
        self.text = text          # this node's piece of the text
        self.pages = list(pages)  # from the start of the whole text
        self.children = {}        # first token -> node
        self.last_used = next(clock)
        for page in pages:
            users[page] += 1

clock = itertools.count()  # 0, 1, 2, ...
root = Node([], [])        # the tree starts empty
```

<div class="impl-sub">Longest prefix match</div>

```python
def longest_match(tokens):
    # Walk down the tree, token by token, for as long as the text
    # agrees. In the diagram, 4 tokens match in the first node, and
    # 6 more in the node that starts with "Write".
    node, matched = root, 0
    while matched < len(tokens) and tokens[matched] in node.children:
        node = node.children[tokens[matched]]
        node.last_used = next(clock)  # so it is not evicted soon
        same = count_same(node.text, tokens[matched:])
        matched += same
        if same < len(node.text):
            break  # the match ends inside this node
    # Only now, look up the pages that hold these tokens.
    return matched, node.pages[:ceil(matched / PAGE_SIZE)]

def count_same(a, b):
    # How many tokens two texts share at the start.
    same = 0
    while same < min(len(a), len(b)) and a[same] == b[same]:
        same += 1
    return same
```

<div class="impl-sub">Page sharing and copy-on-write</div>

```python
def reuse_prefix(request):
    matched, pages = longest_match(request.text[:-1])
    # In the diagram, pages hold 4 tokens and 10 tokens match:
    # 2 full pages and 2 extra tokens.
    full, extra = divmod(matched, PAGE_SIZE)
    for page in pages[:full]:  # full pages: share, as in v9
        users[page] += 1
        request.pages.append(page)
    request.cached = full * PAGE_SIZE

    if extra:                  # part of a page: copy that part
        source = pages[full]
        users[source] += 1     # hold it, `grow` may evict pages
        if grow(request, matched):  # adds one page
            copy_slots(source, request.pages[-1], extra)
            request.cached = matched
        let_go(source)

def copy_slots(source, target, count):
    for layer in range(LAYERS):
        k, v = pool[layer].k, pool[layer].v
        k[target, :, :count] = k[source, :, :count]
        v[target, :, :count] = v[source, :, :count]
```

<div class="impl-sub">Saving a text</div>

```python
def save_text(tokens, pages):
    # A request can have more pages than these tokens need.
    pages = pages[:ceil(len(tokens) / PAGE_SIZE)]
    # Walk down the tree, as in longest_match. In the diagram, this
    # takes three rounds: go past the first node, cut the second one
    # after "sea", and add "for me" below the cut.
    node, matched = root, 0
    while matched < len(tokens):
        first, rest = tokens[matched], tokens[matched:]
        if first not in node.children:
            node.children[first] = Node(rest, pages)
            return
        child = node.children[first]
        child.last_used = next(clock)
        same = count_same(child.text, rest)
        matched += same
        if same < len(child.text) and same < len(rest):
            # The two texts differ inside this node, so cut it there.
            child = split(node, child, same, matched)
        node = child

def split(parent, child, same, matched):
    # Cut `child` in two. `same` counts the shared tokens from the
    # start of this node, `matched` from the start of the text: 6
    # and 10 in the diagram. The upper part gets these 6 tokens and
    # pages 0, 2, 3. `child` keeps "in Greek" and its own pages.
    upper = Node(child.text[:same],
                 child.pages[:ceil(matched / PAGE_SIZE)])
    child.text = child.text[same:]
    upper.children[child.text[0]] = child
    parent.children[upper.text[0]] = upper
    return upper
```

A node counts as a user of its pages, like `saved` in v9. In `update`, this replaces `save_pages(request)`:

```python
if count > 1:  # a piece of a prompt, others can use it right away
    save_text(request.text[:request.cached], request.pages)
```

<div class="impl-sub">LRU eviction</div>

```python
def release(request):
    save_text(request.text[:request.cached], request.pages)
    for page in request.pages:
        let_go(page)
    request.pages = []

def evict():
    # Remove the least recently used leaf, a node without children.
    leaves = [(parent, node) for parent, node in all_nodes(root)
              if not node.children]
    if not leaves:
        return False
    parent, leaf = min(leaves, key=lambda pair: pair[1].last_used)
    del parent.children[leaf.text[0]]
    # Pages that others still use stay. In the diagram, removing
    # "in Greek" frees nothing, because the node above it has the
    # same pages. Then `grow` calls evict again.
    for page in leaf.pages:
        let_go(page)
    return True

def all_nodes(parent):
    for node in parent.children.values():
        yield parent, node
        yield from all_nodes(node)
```

Unlike in v9, the leaf may still be in use. If we always kept those, a request could get stuck, waiting for a page that only its own prefix keeps in the tree.

</details>

Full code: [`prefix_cache.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/paged/prefix_cache.py#L202) and [`scheduler.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/paged/scheduler.py#L243)

<div class="gpu-stat"><span class="stat-tag">v10 · H100</span><span><strong>5,759 tokens/s</strong>, within 1% of v9. The cache supplies 75% of all prompt tokens, compared with 74%.</span></div>

With pages of 16 tokens, the tree saves at most 15 tokens of reading per request. On this traffic, that is too little to make a difference.

## v11 · Speculative Decoding

<p class="sec-sub">Guess the next few tokens, and check all the guesses in one pass.</p>

Decode fetches all the weights to produce a single token per request. But the model returns scores after *every* token it reads. So if we could guess the next four tokens, one pass could check all of them. The guesses are called **draft tokens**. Every correct guess saves a pass. At the first wrong one, we take the model’s own choice and drop the rest. Apart from rounding, the output is the same as without guessing. This is [speculative decoding](https://arxiv.org/abs/2211.17192) (Leviathan et al., 2023).

The guesses can come from a second, smaller model. We use a cheaper method called [prompt lookup](https://github.com/apoorvumang/prompt-lookup-decoding) (Saxena, 2023): find where the last few tokens appeared earlier in the chat, and guess that the same words follow again.

<iframe class="viz-frame" src="assets/llm-serving/#v11" title="v11 · Speculative Decoding: step-through diagram" loading="lazy" style="height:480px"></iframe>

<details class="impl-box">
<summary class="impl-title">How to build v11</summary>

<div class="impl-sub">One round</div>

```python
serve()                          # changed
    admit()                      # same as v9
    make_room()                  # same as v4
    plan_round()                 # same as v6
    send_all(outbox)             # same as v8
    speculate(plan)              # new, if there are no prompts
        guess_next(text, count)  # new
        grow(...)                # same as v9
        read_guesses(...)        # new
            prepare(plan)        # same as v7
            run_layers(inputs)   # same as v7
        check(guesses, picks)    # new
        release(request)         # same as v10
    start_pass(plan)             # same as v8, if there are prompts
    send_all(outbox)             # same as v8
    update(plan, tokens)         # same as v10
```

<div class="impl-sub">Loop with speculation</div>

```python
def serve():
    outbox = []
    while waiting or running:
        admit()
        make_room()
        plan = plan_round()
        # Requests that generate have exactly one unread token.
        unread = [len(r.text) - r.cached for r, count in plan]
        if max(unread) == 1:   # new in v11
            send_all(outbox)
            outbox = speculate(plan)
        else:                  # there are prompts, same as v8
            picks = start_pass(plan)
            send_all(outbox)
            outbox = update(plan, picks.tolist())
    send_all(outbox)

def speculate(plan):
    # Every request in `plan` reads one token. Add up to
    # MAX_GUESSES = 4 guesses to it.
    drafts = []
    for request, count in plan:
        guesses = guess_next(request.text, MAX_GUESSES)
        if not grow(request, len(request.text) + len(guesses)):
            guesses = []  # no room, so this is a normal decode
        drafts.append(guesses)

    all_picks = read_guesses(plan, drafts)  # one pass for all
    outbox = []
    for (request, _), guesses, picks in zip(plan, drafts, all_picks):
        for token in check(guesses, picks):
            request.text.append(token)
            request.cached += 1  # the token before it is now cached
            outbox.append((request, token))
            if request.done:
                running.remove(request)
                release(request)
                break
    return outbox
```

<div class="impl-sub">Drafting with prompt lookup</div>

```python
def guess_next(text, count):
    # In the diagram, the text ends in "She said". These two words
    # don't appear earlier, but "said" does, so we return the 4
    # tokens after it. We try longer endings first, because a longer
    # match makes a better guess.
    for size in (4, 3, 2, 1):
        ending = text[-size:]
        for start in reversed(range(len(text) - size)):  # latest first
            after = start + size
            if text[start:after] == ending:
                return text[after:after + count]
    return []
```

This searches the whole text each time. Our server looks the words up in a dictionary instead, which finds the same guesses faster.

<div class="impl-sub">One pass over all guesses</div>

```python
def read_guesses(plan, drafts):
    # Say request A reads "said" and 4 guesses, and request B has no
    # guesses and reads 1 token. Then this pass reads 6 tokens.
    longer = []
    for (request, count), guesses in zip(plan, drafts):
        request.text += guesses  # only for this pass
        longer.append((request, count + len(guesses)))
    inputs = prepare(longer)
    # inputs[1] says after which tokens we want scores. Until now,
    # it was the last token of each request. Here it is every token.
    inputs[1] = torch.arange(len(inputs[0]), device=GPU)
    picks = run_layers(inputs).argmax(dim=-1).tolist()

    # Cut the 6 picks up again: the first 5 are for A, one is for B.
    all_picks = []
    for (request, count), guesses in zip(longer, drafts):
        del request.text[len(request.text) - len(guesses):]
        all_picks.append(picks[:count])
        picks = picks[count:]
    return all_picks
```

<div class="impl-sub">Verifying the draft tokens</div>

```python
def check(guesses, picks):
    # In the diagram, the model reads "said" and the four guesses.
    # picks[0] is its choice after "said", so it checks guesses[0].
    # picks[1] is its choice after "the", so it checks guesses[1].
    right = 0
    while right < len(guesses) and guesses[right] == picks[right]:
        right += 1
    # The right guesses, and one more token: the model's own choice
    # in place of the first wrong guess, or after the last one.
    return picks[:right + 1]
```

Passes with guesses lose two earlier gains, in our server too:

- **No recording (v7):** our recordings read exactly one token per request, so they don’t fit here.
- **Less overlap (v8):** the loop sends the last tokens first, and only then starts the next pass. This is simpler, but the GPU waits longer.

<div class="impl-sub">Common pitfalls</div>

- **Wrong guesses leave data in the cache.** There is no need to erase it. `cached` stops before it, and the next pass writes over it.

</details>

Full code: [`speculation.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/5dec82195106824f122239ecc81c712ac0601ea2/server/paged/speculation.py#L110)

<div class="gpu-stat"><span class="stat-tag">v11 · H100</span><span><strong>5,197 tokens/s</strong>, 10% less than v10. Only 21% of the guesses were correct.</span></div>

Speculation helps when reading a few more tokens costs almost nothing, which depends on how many requests share a pass:

- **128 users:** a decode pass read 434 tokens instead of 121, and took 26.6 ms instead of 13.5 ms, of which 5.2 ms went into finding the guesses. It produced only 1.6× as many tokens, so the server became slower.
- **8 users:** in a 60-second test, throughput rose from 974 to 1,101 tokens/s (13%), although only 17% of the guesses were correct.

On text that repeats itself more, such as code edits, more guesses should be correct. We didn’t test that.

## Results

<p class="sec-sub">The same chat traffic, one H100, 128 users, averaged over 600 seconds.</p>

### All Versions

<figure class="chart-card" aria-label="Throughput of every version, vLLM and SGLang">
<div class="chart-title">Throughput (tokens/s, higher is better)</div>
<div class="hbar"><span><b>v0</b> no KV cache</span><div class="hbar-track"><div class="hbar-fill" style="width:0.21%"></div></div><span class="hbar-val">12</span></div>
<div class="hbar"><span><b>v1</b> KV caching</span><div class="hbar-track"><div class="hbar-fill" style="width:1.14%"></div></div><span class="hbar-val">66</span></div>
<div class="hbar"><span><b>v2</b> static batching</span><div class="hbar-track"><div class="hbar-fill" style="width:1.71%"></div></div><span class="hbar-val">99</span></div>
<div class="hbar"><span><b>v3</b> continuous batching</span><div class="hbar-track"><div class="hbar-fill" style="width:3.25%"></div></div><span class="hbar-val">188</span></div>
<div class="hbar"><span><b>v4</b> paged KV cache</span><div class="hbar-track"><div class="hbar-fill" style="width:3.57%"></div></div><span class="hbar-val">207</span></div>
<div class="hbar"><span><b>v5</b> paged attention</span><div class="hbar-track"><div class="hbar-fill" style="width:23.01%"></div></div><span class="hbar-val">1,333</span></div>
<div class="hbar"><span><b>v6</b> chunked prefill</span><div class="hbar-track"><div class="hbar-fill" style="width:23.31%"></div></div><span class="hbar-val">1,350</span></div>
<div class="hbar"><span><b>v7</b> fused kernels, CUDA graphs</span><div class="hbar-track"><div class="hbar-fill" style="width:26.69%"></div></div><span class="hbar-val">1,546</span></div>
<div class="hbar"><span><b>v8</b> CPU–GPU overlap</span><div class="hbar-track"><div class="hbar-fill" style="width:52.43%"></div></div><span class="hbar-val">3,036</span></div>
<div class="hbar"><span><b>v9</b> prefix caching by hash</span><div class="hbar-track"><div class="hbar-fill" style="width:100.00%"></div></div><span class="hbar-val">5,791</span></div>
<div class="hbar"><span><b>v10</b> prefix caching by radix tree</span><div class="hbar-track"><div class="hbar-fill" style="width:99.44%"></div></div><span class="hbar-val">5,759</span></div>
<div class="hbar"><span><b>v11</b> speculative decoding</span><div class="hbar-track"><div class="hbar-fill" style="width:89.74%"></div></div><span class="hbar-val">5,197</span></div>
<div class="hbar ref"><span><b>vLLM</b> </span><div class="hbar-track"><div class="hbar-fill" style="width:96.75%"></div></div><span class="hbar-val">5,603</span></div>
<div class="hbar ref"><span><b>SGLang</b> </span><div class="hbar-track"><div class="hbar-fill" style="width:95.00%"></div></div><span class="hbar-val">5,502</span></div>
<figcaption>Fig 6. Throughput of every version on one GPU. v0 and v1 serve one request at a time, v2 and v3 eight, and the others up to 128.</figcaption>
</figure>

We can see that three versions account for most of the gain. Paged attention (v5) makes it possible to run 128 requests together without copying their caches. Removing the CPU work between passes (v8) keeps the GPU busy. And prefix caching (v9) skips three quarters of the prompt tokens.

<div class="table-container">
<table>
<thead><tr><th>Server</th><th class="num">Throughput,<br>tokens/s</th><th class="num">TTFT, ms<br>p50 / p99</th><th class="num">TPOT, ms<br>mean / p99</th><th class="num">Goodput,<br>requests/s</th></tr></thead>
<tbody>
<tr><td>v0<span class="wide-only"> · no KV cache</span></td><td class="num">12</td><td class="num">– / –</td><td class="num">– / –</td><td class="num">0.00</td></tr>
<tr><td>v1<span class="wide-only"> · KV caching</span></td><td class="num">66</td><td class="num">347,040 / –</td><td class="num">14.8 / –</td><td class="num">0.00</td></tr>
<tr><td>v2<span class="wide-only"> · static batching</span></td><td class="num">99</td><td class="num">227,382 / –</td><td class="num">27.9 / –</td><td class="num">0.00</td></tr>
<tr><td>v3<span class="wide-only"> · continuous batching</span></td><td class="num">188</td><td class="num">112,959 / –</td><td class="num">42.0 / –</td><td class="num">0.00</td></tr>
<tr><td>v4<span class="wide-only"> · paged KV cache</span></td><td class="num">207</td><td class="num">723 / –</td><td class="num">611.8 / –</td><td class="num">0.02</td></tr>
<tr><td>v5<span class="wide-only"> · paged attention</span></td><td class="num">1,333</td><td class="num">155 / 551</td><td class="num">94.7 / 117.6</td><td class="num">0.13</td></tr>
<tr><td>v6<span class="wide-only"> · chunked prefill</span></td><td class="num">1,350</td><td class="num">201 / 471</td><td class="num">94.5 / 121.9</td><td class="num">0.14</td></tr>
<tr><td>v7<span class="wide-only"> · fused kernels, CUDA graphs</span></td><td class="num">1,546</td><td class="num">174 / 405</td><td class="num">82.8 / 110.6</td><td class="num">0.15</td></tr>
<tr><td>v8<span class="wide-only"> · CPU–GPU overlap</span></td><td class="num">3,036</td><td class="num">141 / 1,089</td><td class="num">42.0 / 72.8</td><td class="num">16.73</td></tr>
<tr><td>v9<span class="wide-only"> · prefix caching by hash</span></td><td class="num">5,791</td><td class="num">67 / 590</td><td class="num">22.1 / 37.4</td><td class="num">34.23</td></tr>
<tr><td>v10<span class="wide-only"> · prefix caching by radix tree</span></td><td class="num">5,759</td><td class="num">69 / 597</td><td class="num">22.2 / 36.7</td><td class="num">34.09</td></tr>
<tr><td>v11<span class="wide-only"> · speculative decoding</span></td><td class="num">5,197</td><td class="num">75 / 582</td><td class="num">26.1 / 49.5</td><td class="num">30.39</td></tr>
<tr><td>vLLM</td><td class="num">5,603</td><td class="num">75 / 524</td><td class="num">22.5 / 35.1</td><td class="num">33.10</td></tr>
<tr><td>SGLang</td><td class="num">5,502</td><td class="num">62 / 511</td><td class="num">23.3 / 38.4</td><td class="num">32.44</td></tr>
</tbody>
</table>
</div>

The median (p50) is the value that half of the requests stay below, and 99% stay below the p99. Latency counts only requests that start and finish within the 600 seconds. For v0 there were none, because of the long queue, and for v1 to v4 there were too few for a p99.

### Comparison with vLLM and SGLang

v9 sends **3.4% more tokens per second than vLLM** and **5.3% more than SGLang**, and has the highest goodput. SGLang has the lowest TTFT, both at the median (62 ms, compared with 67 ms for v9) and at the p99 (511 ms, compared with 590 ms).

<div class="results-grid" role="region" aria-label="Benchmark comparison of v9, v10, vLLM and SGLang across four metrics">
<div class="metric-card"><div class="metric-head"><span class="metric-name">Throughput</span><span class="metric-dir">tokens/s, higher is better</span></div><div class="metric-row best"><span>v9</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:100.0%"></div></div><span class="metric-val">5,791</span></div><div class="metric-row"><span>v10</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:99.4%"></div></div><span class="metric-val">5,759</span></div><div class="metric-row"><span>vLLM</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:96.7%"></div></div><span class="metric-val">5,603</span></div><div class="metric-row"><span>SGLang</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:95.0%"></div></div><span class="metric-val">5,502</span></div><p class="metric-note">All tokens sent, summed over the 128 users.</p></div>
<div class="metric-card"><div class="metric-head"><span class="metric-name">Goodput</span><span class="metric-dir">requests/s, higher is better</span></div><div class="metric-row best"><span>v9</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:100.0%"></div></div><span class="metric-val">34.23</span></div><div class="metric-row"><span>v10</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:99.6%"></div></div><span class="metric-val">34.09</span></div><div class="metric-row"><span>vLLM</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:96.7%"></div></div><span class="metric-val">33.10</span></div><div class="metric-row"><span>SGLang</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:94.8%"></div></div><span class="metric-val">32.44</span></div><p class="metric-note">Requests with a TTFT of at most 1 second and a TPOT of at most 50 ms.</p></div>
<div class="metric-card"><div class="metric-head"><span class="metric-name">TTFT, p50</span><span class="metric-dir">ms, lower is better</span></div><div class="metric-row"><span>v9</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:90.4%"></div></div><span class="metric-val">67</span></div><div class="metric-row"><span>v10</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:92.4%"></div></div><span class="metric-val">69</span></div><div class="metric-row"><span>vLLM</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:100.0%"></div></div><span class="metric-val">75</span></div><div class="metric-row best"><span>SGLang</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:82.9%"></div></div><span class="metric-val">62</span></div><p class="metric-note">Half of all replies start within this time.</p></div>
<div class="metric-card"><div class="metric-head"><span class="metric-name">TTFT, p99</span><span class="metric-dir">ms, lower is better</span></div><div class="metric-row"><span>v9</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:98.8%"></div></div><span class="metric-val">590</span></div><div class="metric-row"><span>v10</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:100.0%"></div></div><span class="metric-val">597</span></div><div class="metric-row"><span>vLLM</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:87.8%"></div></div><span class="metric-val">524</span></div><div class="metric-row best"><span>SGLang</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:85.6%"></div></div><span class="metric-val">511</span></div><p class="metric-note">99% of all replies start within this time.</p></div>
</div>

The throughput above is an average over 600 seconds. The following figure shows it for each minute:

<figure class="chart-card" aria-label="Throughput in each minute of the measurement for v9, vLLM and SGLang">
<div class="chart-title">Throughput in each minute (tokens/s)</div>
<div class="viz-legend"><span class="viz-legend-item"><span class="viz-swatch line-one"></span>v9, average 5,791</span><span class="viz-legend-item"><span class="viz-swatch line-two"></span>vLLM, average 5,603</span><span class="viz-legend-item"><span class="viz-swatch line-three"></span>SGLang, average 5,502</span></div><div class="plot"><div class="plot-y"><span>6,500</span><span>6,000</span><span>5,500</span><span>5,000</span></div><div class="plot-area"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><path class="plot-line" d="M0 66.7 L100 66.7"/><path class="plot-line" d="M0 33.3 L100 33.3"/><path class="path-one" d="M5 4.2 L15 29.5 L25 34.5 L35 47.5 L45 44.9 L55 54.1 L65 58.5 L75 62.3 L85 50.6 L95 86.6"/><path class="path-two" d="M5 36.7 L15 47.5 L25 49.1 L35 57.3 L45 61.2 L55 63.9 L65 69.9 L75 64.2 L85 67.3 L95 81.2"/><path class="path-three" d="M5 42.1 L15 56.6 L25 58.7 L35 64.9 L45 68.3 L55 71.1 L65 68.5 L75 75.2 L85 76.9 L95 83.3"/></svg><span class="plot-col" tabindex="0"><span class="plot-tip"><b>Minute 1</b><span>v9 6,437</span><span>vLLM 5,950</span><span>SGLang 5,868</span></span></span><span class="plot-col" tabindex="0"><span class="plot-tip"><b>Minute 2</b><span>v9 6,058</span><span>vLLM 5,787</span><span>SGLang 5,651</span></span></span><span class="plot-col" tabindex="0"><span class="plot-tip"><b>Minute 3</b><span>v9 5,982</span><span>vLLM 5,763</span><span>SGLang 5,620</span></span></span><span class="plot-col" tabindex="0"><span class="plot-tip"><b>Minute 4</b><span>v9 5,787</span><span>vLLM 5,640</span><span>SGLang 5,527</span></span></span><span class="plot-col" tabindex="0"><span class="plot-tip"><b>Minute 5</b><span>v9 5,827</span><span>vLLM 5,582</span><span>SGLang 5,475</span></span></span><span class="plot-col" tabindex="0"><span class="plot-tip"><b>Minute 6</b><span>v9 5,688</span><span>vLLM 5,541</span><span>SGLang 5,433</span></span></span><span class="plot-col" tabindex="0"><span class="plot-tip"><b>Minute 7</b><span>v9 5,623</span><span>vLLM 5,452</span><span>SGLang 5,473</span></span></span><span class="plot-col" tabindex="0"><span class="plot-tip"><b>Minute 8</b><span>v9 5,566</span><span>vLLM 5,537</span><span>SGLang 5,372</span></span></span><span class="plot-col" tabindex="0"><span class="plot-tip"><b>Minute 9</b><span>v9 5,741</span><span>vLLM 5,491</span><span>SGLang 5,346</span></span></span><span class="plot-col" tabindex="0"><span class="plot-tip"><b>Minute 10</b><span>v9 5,201</span><span>vLLM 5,282</span><span>SGLang 5,251</span></span></span></div></div><div class="plot-x"><span>1</span><span>2</span><span>3</span><span>4</span><span>5</span><span>6</span><span>7</span><span>8</span><span>9</span><span>10</span></div>
<figcaption>Fig 7. Throughput over the 600 seconds. The vertical axis starts at 5,000. Hover over or tap a minute to see its values. All three servers slow down over time, partly because the prompts get longer as the conversations continue.</figcaption>
</figure>

**Limitations:** Each number comes from a single run, so differences of a few percent should be read with care. This is also one model, one GPU and one kind of traffic, and we tuned our server on that same traffic. vLLM and SGLang support many models, settings and GPUs. A small program that does one thing can skip a lot of work, which probably explains much of our lead.

## Takeaways

**Test everything against v0.** It is slow, but hard to get wrong. Every later version should generate the same tokens, so we can run both on a tiny model on a CPU and compare them in seconds. The test should reach the rare cases: memory running out in the middle of a reply, two prompts that start to differ in the middle of a page, a request that ends on its first token. On a GPU, compare the scores with a small tolerance instead, because rounding can change which of two close tokens wins.

**Measure every step, because some don’t pay off.** Batching, paged attention, keeping the GPU busy and prefix caching brought the big gains. Paging alone let the server take on all 128 users, but didn’t raise throughput until attention could read the pages in place. The second GPU, the radix tree and speculation each remove some work, but on this traffic they added as much or more. At every version it helped to ask which work was removed, and what took its place.

All versions are in [the repository](https://github.com/prabhavag/llm-serving-benchmarking): the engine in [`server/`](https://github.com/prabhavag/llm-serving-benchmarking/tree/main/server), the checks in [`tests/`](https://github.com/prabhavag/llm-serving-benchmarking/tree/main/tests), and the speed tests in [`bench/`](https://github.com/prabhavag/llm-serving-benchmarking/tree/main/bench).

Some of the diagrams, such as the one in v9, follow Jia-Bin Huang’s video [How LLM Serving Actually Works](https://www.youtube.com/watch?v=T4SRu-trimA).

## References

- Agrawal, A., Panwar, A., Mohan, J., Kwatra, N., Gulavani, B. S., &amp; Ramjee, R. (2023). *SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills*. [https://arxiv.org/abs/2308.16369](https://arxiv.org/abs/2308.16369)
- Agrawal, A., Kedia, N., Panwar, A., Mohan, J., Kwatra, N., Gulavani, B. S., Tumanov, A., &amp; Ramjee, R. (2024). *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*. OSDI 2024. [https://arxiv.org/abs/2403.02310](https://arxiv.org/abs/2403.02310)
- Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., &amp; Sanghai, S. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. [https://arxiv.org/abs/2305.13245](https://arxiv.org/abs/2305.13245)
- Azure. (2024). *Azure LLM Inference Trace 2024*. [https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md)
- Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., &amp; Jumper, J. (2023). *Accelerating Large Language Model Decoding with Speculative Sampling*. [https://arxiv.org/abs/2302.01318](https://arxiv.org/abs/2302.01318)
- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., &amp; Ré, C. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. [https://arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)
- Dao, T. (2023). *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*. [https://arxiv.org/abs/2307.08691](https://arxiv.org/abs/2307.08691)
- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., &amp; Stoica, I. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023. [https://arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)
- Leviathan, Y., Kalman, M., &amp; Matias, Y. (2023). *Fast Inference from Transformers via Speculative Decoding*. ICML 2023. [https://arxiv.org/abs/2211.17192](https://arxiv.org/abs/2211.17192)
- Patel, P., Choukse, E., Zhang, C., Shah, A., Goiri, Í., Maleki, S., &amp; Bianchini, R. (2024). *Splitwise: Efficient Generative LLM Inference Using Phase Splitting*. [https://arxiv.org/abs/2311.18677](https://arxiv.org/abs/2311.18677)
- Saxena, A. (2023). *Prompt Lookup Decoding*. [https://github.com/apoorvumang/prompt-lookup-decoding](https://github.com/apoorvumang/prompt-lookup-decoding)
- Williams, S., Waterman, A., &amp; Patterson, D. (2009). *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM, 52(4). [https://doi.org/10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785)
- Ye, Z., Chen, L., Lai, R., Lin, W., Zhang, Y., Wang, S., Chen, T., Kasikci, B., Grover, V., Krishnamurthy, A., &amp; Ceze, L. (2025). *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*. [https://arxiv.org/abs/2501.01005](https://arxiv.org/abs/2501.01005)
- Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., &amp; Chun, B.-G. (2022). *Orca: A Distributed Serving System for Transformer-Based Generative Models*. OSDI 2022. [https://www.usenix.org/conference/osdi22/presentation/yu](https://www.usenix.org/conference/osdi22/presentation/yu)
- Zhao, W., Ren, X., Hessel, J., Cardie, C., Choi, Y., &amp; Deng, Y. (2024). *WildChat: 1M ChatGPT Interaction Logs in the Wild*. ICLR 2024. [https://arxiv.org/abs/2405.01470](https://arxiv.org/abs/2405.01470)
- Zheng, L., Chiang, W.-L., Sheng, Y., Li, T., Zhuang, S., Wu, Z., Zhuang, Y., Li, Z., Lin, Z., Xing, E. P., Gonzalez, J. E., Stoica, I., &amp; Zhang, H. (2023). *LMSYS-Chat-1M: A Large-Scale Real-World LLM Conversation Dataset*. [https://arxiv.org/abs/2309.11998](https://arxiv.org/abs/2309.11998)
- Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., &amp; Sheng, Y. (2024). *SGLang: Efficient Execution of Structured Language Model Programs*. [https://arxiv.org/abs/2312.07104](https://arxiv.org/abs/2312.07104)
- Zhong, Y., Liu, S., Chen, J., Hu, J., Zhu, Y., Liu, X., Jin, X., &amp; Zhang, H. (2024). *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*. OSDI 2024. [https://arxiv.org/abs/2401.09670](https://arxiv.org/abs/2401.09670)
