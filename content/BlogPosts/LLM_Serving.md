---
title: "Building an LLM inference server from scratch"
date: 2026-12-21
description: "Twelve versions of a PyTorch server for Llama 3.1 8B, from a plain loop to more throughput than vLLM and SGLang on one H100, with a step-through diagram and short code for each idea."
tags:
  - llm-inference
  - llm-serving
  - kv-cache
  - gpu
draft: false
---

<link rel="stylesheet" href="../assets/llm-serving/post.css">

A language model writes text one **token** at a time (a token is a word or a piece of a word). A model server has to do that for many people at once, on the same GPU. This post builds one from scratch in PyTorch. It starts with a seven-line loop that serves one person slowly, then adds one idea per version until the server is fast.

On a replay of chat traffic with 128 users, the finished server sends **6,249 tokens per second** from one NVIDIA H100 GPU. On the same traffic, two widely used open-source servers reach **5,904** (vLLM) and **5,659** (SGLang). We don’t win everywhere: vLLM’s slowest replies start sooner than ours. The [full comparison](#results-comparison-with-vllm-and-sglang) is at the end.

### Prerequisites

You should know roughly what a transformer is and how attention uses queries, keys and values. Everything about serving is explained when it first comes up. Each version has the same four parts: the problem, a diagram you can step through, the code that changes, and what we measured.

The code blocks are real Python, cut down to the idea. We ran every block as printed. v1 to v6 and v9 to v11 ran on a tiny model on a CPU and wrote the same tokens as v0. The parts that need a GPU (the attention kernel in v5, and most of v7 and v8) ran with simple stand-ins. In all blocks, `model(...)` means one run of the network, called a **pass**. It returns scores for the next token. The full server is in [the GitHub repository](https://github.com/prabhavag/llm-serving-benchmarking).

### Serving metrics

<div class="arch-card" role="region" aria-label="Life of one request">
<div class="arch-title">Request timeline</div>
<div class="life">
<div class="life-part" style="flex:46"><div class="lane"><span class="seg t-h" style="flex:16">in line</span><span class="seg t-b" style="flex:30">reads prompt</span></div><span class="life-name">time to first token (TTFT)</span></div>
<div class="life-part" style="flex:54"><div class="lane"><span class="seg t-c" style="flex:1">1st</span><span class="seg t-c" style="flex:1">2nd</span><span class="seg t-c" style="flex:1">3rd</span><span class="seg t-c" style="flex:1">4th</span><span class="seg t-c" style="flex:1">…</span></div><span class="life-name">time per output token (TPOT)</span></div>
</div>
</div>

- **Throughput:** tokens per second the server sends, added up over all users.
- **Time to first token (TTFT):** how long a user waits before the reply starts, including time in line.
- **Time per output token (TPOT):** the average wait between tokens after that.
- **Goodput:** requests per second that are answered fast enough. Our limits are 1 second for TTFT and 50 ms for TPOT.

Serving more people together raises throughput but can make each of them wait longer. Most of this post is about getting the higher throughput without the longer wait.

### Experimental setup

Everything runs **Llama 3.1 8B Instruct**, a model with 8 billion weights. Stored as 2-byte numbers they take about 16 GB. The GPU is one **H100** with 80 GB of memory.

We use two main tests. **The early test** covers v0 to v5: four requests arrive every second, and the server may work on up to eight at once (one at a time for v0 and v1). **The final test** keeps 128 users busy at once and compares the finished server with vLLM and SGLang. The traffic differs, so numbers from one test can’t be compared with numbers from the other. A few versions have smaller tests of their own, described where they appear. The full [benchmarking methodology](#benchmarking-methodology) is next to the results.

<div class="arch-card" role="region" aria-label="Server anatomy and request latency anatomy">
<div class="arch-title">Server architecture, and which version changes each part</div>
<div class="arch-flow">
<div class="arch-node"><strong>Scheduler</strong><span>Picks which requests go into the next pass.</span><span class="arch-tags">v2 · v3 · v6 · v6b</span></div>
<div class="arch-node"><strong>Model</strong><span>Turns tokens into scores for the next token.</span><span class="arch-tags">v0 · v5 · v7 · v11</span></div>
<div class="arch-node"><strong>KV cache</strong><span>Remembers the text the model has already read.</span><span class="arch-tags">v1 · v4 · v9 · v10</span></div>
<div class="arch-node"><strong>Sampling and streaming</strong><span>Picks the token, turns it into text, sends it.</span><span class="arch-tags">v8</span></div>
</div>
</div>

## v0 · Autoregressive decoding

<p class="sec-sub">To write each token, read the whole text again.</p>

Give the model a list of tokens and it returns, for every position, a score for each token in its vocabulary: how well that token would fit next. To continue the text we need only the scores after the last token. Take the highest one (this is called **greedy decoding**), add it to the list, and run the model again. Feeding each new token back in like this is called **autoregressive decoding**.

<iframe class="viz-frame" src="assets/llm-serving/#v0" title="v0 · Autoregressive decoding: step-through diagram" loading="lazy" style="height:434px"></iframe>

The waste is easy to count. To write three tokens after a three-token prompt, the model reads 3, then 4, then 5 tokens. That is 12 reads for 5 different tokens, and it gets worse as the reply grows.

<div class="impl-box">
<div class="impl-title">How to build v0</div>

```python
def generate(prompt, max_new_tokens):
    tokens = list(prompt)
    for _ in range(max_new_tokens):
        scores = model(tokens)           # read every token again
        next_token = argmax(scores[-1])  # last row: what's next?
        tokens.append(next_token)
        yield next_token
```

The real server also stops when the model picks its special “end of text” token. In our speed tests every reply has a fixed length, so that all servers do the same work.

</div>

Full code: [`Engine._next`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/engines/base.py#L72)

<div class="gpu-stat"><span class="stat-tag">v0 · early test</span><span><strong>54 tokens/s</strong>, one user at a time. Each token takes 16.0 ms.</span></div>

## v1 · KV caching

<p class="sec-sub">Save what the model worked out about old tokens, and read only the new one.</p>

Tokens look at each other in only one place: attention. There, each token turns into three vectors. Its **query** says what it is looking for, its **key** says what it has to offer, and its **value** is the content it passes on. A new token compares its query with the keys of all earlier tokens and mixes their values.

Earlier tokens never look ahead. So adding “blue” can’t change the key or value of “The”, “sky” or “is”, and there is no reason to compute them again. Save them in GPU memory, for each of the model’s 32 layers. That store is the **KV cache**.

<iframe class="viz-frame" src="assets/llm-serving/#v1" title="v1 · KV caching: step-through diagram" loading="lazy" style="height:418px"></iframe>

Writing a reply now has two phases, and the rest of the post leans on these names. **Prefill** reads the whole prompt in one pass and produces the first token. **Decode** then reads one token per pass and writes the next. A token that was just written is not in the cache yet. It gets there when the next pass reads it.

<div class="impl-box">
<div class="impl-title">How to build v1</div>

<div class="impl-sub">Prefill and decode loop</div>

```python
def generate(prompt, max_new_tokens):
    new_tokens = list(prompt)  # not read by the model yet
    cached = 0                 # how many tokens are in the cache
    for _ in range(max_new_tokens):
        scores = model(new_tokens, start=cached)
        cached += len(new_tokens)
        next_token = argmax(scores[-1])
        new_tokens = [next_token]      # all the next pass reads
        yield next_token
```

<div class="impl-sub">Attention with a KV cache</div>

```python
def attention(x, start, cache):
    # x: the new tokens only. The first sits at position `start`.
    q, k, v = make_qkv(x, start)
    end = start + len(x)
    cache.k[start:end] = k
    cache.v[start:end] = v
    # Each new token looks at itself and everything before it.
    return attend(q, cache.k[:end], cache.v[:end])
```

<div class="impl-sub">Common pitfalls</div>

- **Positions keep counting.** Llama mixes each token’s position into its query and key. The fourth token is at position 3, even when it is the only token in the pass.
- **In the prompt pass, tokens still can’t look ahead.** `attend` has to hide later tokens from earlier ones.

</div>

Full code: [`Engine._next`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/engines/base.py#L72)

<div class="gpu-stat"><span class="stat-tag">v1 · early test</span><span><strong>69 tokens/s</strong>, up from 54. Each token takes 14.1 ms, down from 16.0 ms.</span></div>

### Compute-bound prefill, memory-bound decode

Why isn’t v1 much faster than v0? Most prompts that finished in this test were short, about 55 tokens, so there was little to re-read. The larger reason is what a pass costs. A GPU has thousands of arithmetic units and one big memory. In every pass, all the weights have to travel from memory to those units, whether the pass reads one token or a thousand. Here are the best possible times on an H100, from its published speeds:

<div class="cost-grid" role="region" aria-label="Prefill compute-bound versus decode memory-bound comparison">
<div class="metric-card">
<div class="metric-name">Prefill: read 1,000 tokens in one pass</div>
<div class="cost-row"><span>fetch weights</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:28%"></div></div><span class="metric-val">4.5 ms</span></div>
<div class="cost-row best"><span>arithmetic</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:100%"></div></div><span class="metric-val">16 ms</span></div>
<p class="metric-note"><strong>Compute-bound:</strong> the arithmetic units are the limit. They are fully used.</p>
</div>
<div class="metric-card">
<div class="metric-name">Decode: read 1 token in one pass</div>
<div class="cost-row best"><span>fetch weights</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:28%"></div></div><span class="metric-val">4.5 ms</span></div>
<div class="cost-row"><span>arithmetic</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:.4%"></div></div><span class="metric-val">0.016 ms</span></div>
<p class="metric-note"><strong>Memory-bound:</strong> fetching is the limit. The arithmetic units sit idle almost the whole time.</p>
</div>
</div>

So one user can never get more than about 220 tokens per second from this GPU, and most of its arithmetic goes unused. We are at 14.1 ms, well above the 4.5 ms limit. Part of that gap is the CPU, which hands work to the GPU in many small pieces. We come back to it in v7 and v8. First, the idle arithmetic: we can fill it with other users.

## v2 · Static batching

<p class="sec-sub">Fetch the weights once and advance several users with them.</p>

Put several requests through the model together, as a **batch**. One trip of the weights now produces a token for each of them. The model expects a rectangular table with one row per request, so shorter prompts are filled up with dummy **padding** tokens on the left.

In the diagram, the server has two rows. A wants 4 tokens and B wants 2. C also wants 2, but has to wait in line.

<iframe class="viz-frame" src="assets/llm-serving/#v2" title="v2 · Static batching: step-through diagram" loading="lazy" style="height:512px"></iframe>

The batch stays together until its longest reply is done. B finishes early, but its row keeps running on dummy tokens while C waits.

<div class="impl-box">
<div class="impl-title">How to build v2</div>

<div class="impl-sub">Request state (every later version uses this)</div>

```python
class Request:
    def __init__(self, prompt, max_new_tokens):
        self.prompt = list(prompt)
        self.max_new_tokens = max_new_tokens
        self.new_tokens = list(prompt)  # not read by the model yet
        self.cached = 0                 # tokens in the KV cache
        self.output = []
        self.done = False

    def emit(self, token):              # send a token to the user
        self.output.append(token)
        full = len(self.output) == self.max_new_tokens
        self.done = full or token == END_OF_TEXT
```

<div class="impl-sub">Static batching loop</div>

```python
def run_batch(batch):
    # Pad on the left, so every prompt ends in the same column.
    width = max(len(r.prompt) for r in batch)
    pads = [width - len(r.prompt) for r in batch]
    rows = [[PAD] * pad + r.prompt for pad, r in zip(pads, batch)]

    column = 0
    while not all(r.done for r in batch):
        scores = model(rows, start=column, pads=pads)
        column += len(rows[0])
        for r, row in zip(batch, scores):
            if not r.done:
                r.emit(argmax(row[-1]))
        # A finished row still runs, on a dummy token.
        rows = [[PAD if r.done else r.output[-1]] for r in batch]
```

<div class="impl-sub">Common pitfalls</div>

- **Count positions from the first real token.** With 3 padding tokens, B’s first word is in column 3 but at position 0. That is why `model` gets `pads`.
- **Hide the padding.** Real tokens must not look at padding tokens. The padding tokens themselves still need something to look at, or their attention divides by zero and the row fills with invalid numbers.

</div>

Full code: [`static_batch.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/engines/static_batch.py#L42)

<div class="gpu-stat"><span class="stat-tag">v2 · early test</span><span><strong>169 tokens/s</strong> with up to 8 requests in a batch, 2.4× v1.</span></div>

## v3 · Continuous batching

<p class="sec-sub">When someone finishes, give their row to the next person right away.</p>

v2 looks at the line only when a whole batch has finished. v3 looks after every pass, an idea from the [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) paper. When B finishes, C takes B’s row in the very next pass.

<iframe class="viz-frame" src="assets/llm-serving/#v3" title="v3 · Continuous batching: step-through diagram" loading="lazy" style="height:512px"></iframe>

<div class="impl-box">
<div class="impl-title">How to build v3</div>

<div class="impl-sub">Continuous batching loop</div>

```python
def serve():
    while waiting or running:
        # Give each free row to the next request in line.
        newcomers = []
        while waiting and free_rows:
            request = waiting.popleft()
            request.row = free_rows.pop()
            newcomers.append(request)
        running.extend(newcomers)

        step(newcomers)  # read the new prompts
        step(running)    # then one more token for everyone

def step(batch):
    batch = list(batch)
    if not batch:
        return
    for request, scores in zip(batch, model(batch)):
        request.cached += len(request.new_tokens)
        token = argmax(scores)
        request.new_tokens = [token]
        request.emit(token)
        if request.done:
            running.remove(request)
            free_rows.append(request.row)  # reusable right away
```

Here `waiting` is the line, `running` is the list of requests that have a row, and `free_rows` holds the unused row numbers. `model(batch)` now reads each request’s `new_tokens` and returns the scores after its last one. Inside each layer it does what v1 did, with `request.row` choosing which part of the cache to use.

<div class="impl-sub">Common pitfalls</div>

- **Every row is at its own position.** A may be writing its 40th token while C writes its 2nd, so each row uses its own `cached` count.
- **A reused row still holds the last user’s data.** Never let a request look past the end of its own text.

</div>

Full code: [`continuous_batch.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/engines/continuous_batch.py#L66) and [`llama.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/model/llama.py#L227)

<div class="gpu-stat"><span class="stat-tag">v3 · early test</span><span><strong>318 tokens/s</strong> with the same 8 rows, 1.9× v2.</span></div>

### KV cache memory usage

The cache is large. For every token, each of the 32 layers saves 8 keys and 8 values (one of each per key/value head), each made of 128 numbers:

<div class="factors" role="img" aria-label="2 times 8 times 128 numbers times 2 bytes times 32 layers equals 128 kibibytes per token">
<span><b>2</b>key + value</span><i>×</i><span><b>8</b>heads</span><i>×</i><span><b>128</b>numbers</span><i>×</i><span><b>2</b>bytes</span><i>×</i><span><b>32</b>layers</span><i>=</i><span class="total"><b>128 KiB</b>per token</span>
</div>

v3 doesn’t know how long a reply will be, so it reserves room for 8,192 tokens per row, the longest text we allow. That is **1 GiB per user**, even for a three-word question. For 128 users it would take 128 GiB, and the GPU has 80 GB.

## v4 · Paged KV cache

<p class="sec-sub">Hand out memory in small pages, only when a request needs them.</p>

Operating systems solved this problem for programs long ago, and [PagedAttention](https://arxiv.org/abs/2309.06180) brought the solution to language models. Cut the cache memory into small equal **pages**. Ours hold 16 tokens each. A request gets one page, and another when that is full. When it finishes, its pages go back to the shared pool.

A request’s pages can lie anywhere in memory, so it keeps a list of them in reading order, its **page table**. Finding a token works like finding a line in a book: position 37 is on the request’s page 37 // 16 = 2, slot 37 % 16 = 5.

Since nothing is reserved up front, memory can run out in the middle of a reply. Then v4 pauses the newest request, which is called **preemption**. It keeps the request’s text, throws away its keys and values, and hands its pages to the others. When there is room again, one prefill pass over the saved text rebuilds the cache and the reply goes on. The user sees a delay, but no text is lost or repeated.

The diagram uses 6 pages of 4 tokens. Click a token to see how its place is worked out, or a request to see its pages in order. Two moments to look for: in **round 3**, A’s next page is not next to its others, and in **round 11**, memory runs out.

<iframe class="viz-frame" src="assets/llm-serving/#v4" title="v4 · Paged KV cache: step-through diagram" loading="lazy" style="height:603px"></iframe>

<div class="impl-box">
<div class="impl-title">How to build v4</div>

<div class="impl-sub">Page allocation</div>

Each request gets a new field, `pages = []`. At the start, `free_pages` lists every page.

```python
def grow(request, length):
    # Give the request enough pages to hold `length` tokens.
    needed = ceil(length / PAGE_SIZE) - len(request.pages)
    if needed > len(free_pages):
        return False
    for _ in range(needed):
        page = free_pages.popleft()
        request.pages.append(page)
    return True

def release(request):
    free_pages.extend(request.pages)
    request.pages = []
```

<div class="impl-sub">Preemption</div>

```python
def make_room(request, length, planned):
    # Pause others, newest first, until this request fits.
    # `planned` requests already have a place in this pass.
    while not grow(request, length):
        others = [r for r in running
                  if r is not request and r not in planned]
        victim = others[-1] if others else request
        pause(victim)
        if victim is request:
            return False
    return True

def pause(request):
    running.remove(request)
    release(request)
    # Keep the text, drop the KV. We can rebuild it later.
    request.new_tokens = request.prompt + request.output
    request.cached = 0
    waiting.append(request)
```

Three places in v3’s loop change. A waiting request starts only if `grow` finds pages for its whole text. Before each decode pass, go through the running requests from oldest to newest, call `make_room` for one more token, and leave out any that return `False`. And a finished request calls `release` instead of giving back a row.

<div class="impl-sub">Attention over pages</div>

```python
def find(request, position):
    page = request.pages[position // PAGE_SIZE]
    slot = position % PAGE_SIZE
    return page, slot

def attention(x, request, pool):
    q, k, v = make_qkv(x, request.cached)
    for i in range(len(x)):
        page, slot = find(request, request.cached + i)
        pool.k[page, slot] = k[i]
        pool.v[page, slot] = v[i]

    # Copy the request's pages into one long row. This is slow!
    end = request.cached + len(x)
    keys = pool.k[request.pages].flatten(0, 1)[:end]
    values = pool.v[request.pages].flatten(0, 1)[:end]
    return attend(q, keys, values)
```

<div class="impl-sub">Common pitfalls</div>

- **Never sort the page table.** Its order is the order of the text.
- **Free finished requests before looking for room.** Otherwise you may pause someone to make space for a reply that is already complete.

</div>

How much memory does this save? Here are the first four requests of the final test, laid out all three ways. Each bar is the memory reserved for one request:

<figure class="chart-card" aria-label="Memory reserved for four requests under v2, v3 and v4">
<div class="viz-legend"><span class="viz-legend-item"><span class="viz-swatch fill-used"></span>holds keys and values</span><span class="viz-legend-item"><span class="viz-swatch fill-empty"></span>reserved but empty</span></div>
<div class="occ"><div class="occ-head"><b>v2, padded batch</b><span>61% in use, 1.45 GiB reserved</span></div><div class="occ-bar" style="width:36.15%"><i style="width:43.57%;margin-left:48.26%"></i></div><div class="occ-bar" style="width:36.15%"><i style="width:52.45%;margin-left:40.49%"></i></div><div class="occ-bar" style="width:36.15%"><i style="width:47.28%;margin-left:50.86%"></i></div><div class="occ-bar" style="width:36.15%"><i style="width:100.00%;margin-left:0.00%"></i></div></div><div class="occ"><div class="occ-head"><b>v3, one full row each</b><span>22% in use, 4.00 GiB reserved</span></div><div class="occ-bar" style="width:100.00%"><i style="width:15.75%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:100.00%"><i style="width:18.96%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:100.00%"><i style="width:17.09%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:100.00%"><i style="width:36.15%;margin-left:0.00%"></i></div></div><div class="occ"><div class="occ-head"><b>v4, pages of 16 tokens</b><span>99% in use, 0.88 GiB reserved</span></div><div class="occ-bar" style="width:15.82%"><i style="width:99.54%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:19.14%"><i style="width:99.04%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:17.19%"><i style="width:99.43%;margin-left:0.00%"></i></div><div class="occ-bar" style="width:36.33%"><i style="width:99.50%;margin-left:0.00%"></i></div></div><div class="axis"><span>0</span><span>2,048</span><span>4,096</span><span>6,144</span><span>8,192</span></div>
<figcaption>Bar length is the number of token slots reserved, from 0 to 8,192. The four requests hold 1,290, 1,553, 1,400 and 2,961 tokens. With 16-token pages, a request can waste at most 15 slots, on its last page.</figcaption>
</figure>

Full code: [`pages.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/paged/pages.py#L40) and [`scheduler.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/paged/scheduler.py#L268)

<div class="gpu-stat"><span class="stat-tag">v4 · early test</span><span><strong>162 tokens/s</strong>, half of v3’s 318. Memory is no longer wasted, but the server got slower.</span></div>

## v5 · Paged attention

<p class="sec-sub">Read the pages where they are instead of copying them together.</p>

The slowdown comes from the last lines of v4’s `attention`. PyTorch’s built-in attention wants each request’s keys and values in one unbroken row. So v4 copies all the pages of every request into a temporary row, in all 32 layers, for every single token.

A GPU program that understands page lists doesn’t need the copy. (Programs that run on the GPU are called **kernels**.) [FlashInfer](https://arxiv.org/abs/2501.01005) is a library of such kernels for attention. We give it the pages and a short list of which page belongs to whom.

<iframe class="viz-frame" src="assets/llm-serving/#v5" title="v5 · Paged attention: step-through diagram" loading="lazy" style="height:443px"></iframe>

The list covers the whole batch at once. For the diagram’s two requests, each about to read one token, it looks like this:

<div class="table-container">
<table>
<thead><tr><th>List</th><th>Value</th><th>Meaning</th></tr></thead>
<tbody>
<tr><td><code>pages</code></td><td><code>[0, 1, 4, 2, 3]</code></td><td>A’s pages, then B’s</td></tr>
<tr><td><code>starts</code></td><td><code>[0, 3, 5]</code></td><td>A’s part is 0 to 3, B’s is 3 to 5</td></tr>
<tr><td><code>last_fill</code></td><td><code>[1, 2]</code></td><td>Slots in use on each one’s last page</td></tr>
<tr><td><code>counts</code></td><td><code>[1, 1]</code></td><td>New tokens each one reads in this pass</td></tr>
</tbody>
</table>
</div>

<div class="impl-box">
<div class="impl-title">How to build v5</div>

<div class="impl-sub">Page lists and paged attention</div>

```python
def list_pages(batch):
    # Once per pass: where does each request keep its KV?
    pages, starts, last_fill, counts = [], [0], [], []
    for request in batch:
        count = len(request.new_tokens)
        length = request.cached + count
        used = ceil(length / PAGE_SIZE)
        pages += request.pages[:used]
        starts.append(len(pages))
        last_fill.append((length - 1) % PAGE_SIZE + 1)
        counts.append(count)
    return pages, starts, last_fill, counts

def attention(x, where, pool, page_list):
    # x now holds the new tokens of every request, end to end.
    q, k, v = make_qkv(x, where.positions)
    pool.k[where.pages, where.slots] = k
    pool.v[where.pages, where.slots] = v
    return paged_attend(q, pool, page_list)  # nothing is copied
```

`paged_attend` stands for the FlashInfer kernel. `where` holds the position, page and slot of every new token, found with v4’s `find`.

<div class="impl-sub">Common pitfalls</div>

- **Count the new tokens too.** They are written just before the kernel reads, so `last_fill` has to include them.

</div>

The kernel also saves memory on long prompts, because it never writes out the full table of attention scores ([FlashAttention](https://arxiv.org/abs/2205.14135) explains how). For a 7,168-token prompt, peak memory fell from 73.7 to 56.2 GiB.

Full code: [`paged_attention.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/kernels/paged_attention.py#L91)

<div class="gpu-stat"><span class="stat-tag">v5 · early test</span><span><strong>440 tokens/s</strong>, 2.7× v4 and 1.4× v3.</span></div>

That completes the early test:

<figure class="chart-card" aria-label="Throughput in the early test, v0 to v5 and vLLM">
<div class="chart-title">Throughput in the early test (tokens/s)</div>
<div class="hbar"><span><b>v0</b> no KV cache</span><div class="hbar-track"><div class="hbar-fill" style="width:8.90%"></div></div><span class="hbar-val">54</span></div>
<div class="hbar"><span><b>v1</b> KV caching</span><div class="hbar-track"><div class="hbar-fill" style="width:11.37%"></div></div><span class="hbar-val">69</span></div>
<div class="hbar"><span><b>v2</b> static batching</span><div class="hbar-track"><div class="hbar-fill" style="width:27.84%"></div></div><span class="hbar-val">169</span></div>
<div class="hbar"><span><b>v3</b> continuous batching</span><div class="hbar-track"><div class="hbar-fill" style="width:52.39%"></div></div><span class="hbar-val">318</span></div>
<div class="hbar"><span><b>v4</b> paged cache, pages copied</span><div class="hbar-track"><div class="hbar-fill" style="width:26.69%"></div></div><span class="hbar-val">162</span></div>
<div class="hbar"><span><b>v5</b> pages read in place</span><div class="hbar-track"><div class="hbar-fill" style="width:72.49%"></div></div><span class="hbar-val">440</span></div>
<div class="hbar ref"><span><b>vLLM</b> for reference</span><div class="hbar-track"><div class="hbar-fill" style="width:100.00%"></div></div><span class="hbar-val">607</span></div>
<figcaption>Four requests arrive per second. v0 and v1 serve one at a time, the others up to eight. vLLM kept up with everything that arrived, so 607 is all the work there was, and it may be able to go faster. v0 to v5 fell behind.</figcaption>
</figure>

## v6 · Chunked prefill and mixed batching

<p class="sec-sub">Read long prompts in pieces, so nobody else’s reply freezes.</p>

In v5, a new prompt gets a pass of its own, and everyone who is mid-reply waits for it. For a long prompt that is a visible freeze. The longest gap between two tokens in v5’s early test was 280 ms.

[Sarathi](https://arxiv.org/abs/2308.16369) suggested a fix. Give each pass a **token budget**. First, everyone who is mid-reply gets their one token. Whatever is left of the budget goes to the waiting prompt, which is read in pieces over several passes (**chunked prefill**). A pass that holds replies and a piece of a prompt is a **mixed batch**.

<iframe class="viz-frame" src="assets/llm-serving/#v6" title="v6 · Chunked prefill and mixed batching: step-through diagram" loading="lazy" style="height:422px"></iframe>

<div class="impl-box">
<div class="impl-title">How to build v6</div>

<div class="impl-sub">Scheduling with a token budget</div>

```python
def plan_round():
    # Requests mid-answer need 1 token each, so they go first.
    answering = [r for r in running if len(r.new_tokens) == 1]
    reading = [r for r in running if len(r.new_tokens) > 1]

    budget = TOKEN_BUDGET
    plan = []  # pairs: (request, how many tokens to read now)
    for request in answering + reading:
        count = min(len(request.new_tokens), budget)
        if count == 0 or request not in running:
            continue  # budget spent, or paused a moment ago
        planned = [r for r, _ in plan]
        if make_room(request, request.cached + count, planned):
            plan.append((request, count))
            budget -= count
    return plan
```

<div class="impl-sub">Running a mixed batch</div>

```python
def run_round():
    plan = plan_round()
    # One pass reads prompt pieces and answers side by side.
    for (request, count), scores in zip(plan, model(plan)):
        request.cached += count
        request.new_tokens = request.new_tokens[count:]
        if request.new_tokens:
            continue  # prompt not finished, nothing to say yet
        token = argmax(scores)
        request.new_tokens = [token]
        request.emit(token)
        if request.done:
            running.remove(request)
            release(request)
```

New requests now join `running` right away, without a pass of their own. In v5’s `list_pages`, `count` comes from the plan.

<div class="impl-sub">Common pitfalls</div>

- **A piece can only look back.** The fifth prompt token sees tokens 1 to 5, even though 6 to 8 are in the same pass.
- **Always move `cached` forward,** also for a piece that produces no output. Otherwise the next pass reads the same piece again.

</div>

The budget is a trade-off. A small one keeps the gaps short but spreads a prompt over more passes, so its first token comes later. A large one does the opposite. The final test uses 8,192, which leaves room to read almost any single prompt in one go, next to 128 replies.

Full code: [`scheduler.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/paged/scheduler.py#L320)

<div class="gpu-stat"><span class="stat-tag">v6 · small test</span><span>Over 25 requests with a budget of 512, the longest gap fell <strong>from 75 to 61 ms</strong> at the same speed (278 and 281 tokens/s). Cutting prompts up without sharing the pass didn’t help (74 ms).</span></div>

## v6b · Prefill–decode disaggregation (side experiment)

<p class="sec-sub">If prompts get in the way of replies, why not separate them?</p>

Systems like [Splitwise](https://arxiv.org/abs/2311.18677) and [DistServe](https://arxiv.org/abs/2401.09670) run prefill and decode on different GPUs, which is called **disaggregation**. Both GPUs hold the full model. The catch is that the reply GPU can’t start until the prompt’s keys and values have been copied over to it.

<iframe class="viz-frame" src="assets/llm-serving/#v6b" title="v6b · Prefill–decode disaggregation: step-through diagram" loading="lazy" style="height:388px"></iframe>

For a typical prompt in the final test (1,162 tokens, 73 pages), that copy is 146 MiB.

<div class="impl-box">
<div class="impl-title">How to build v6b</div>

- **Hand out pages for both GPUs together,** so page 5 on one matches page 5 on the other. Then the copy needs no translation.
- **Copy after the last piece of the prompt.** That pass also produces the first token, which becomes the first input on the reply GPU.

</div>

Full code: [`disaggregated.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/paged/disaggregated.py#L114)

<div class="gpu-stat"><span class="stat-tag">v6b · small test, 2 GPUs</span><span>Splitting the work took <strong>9.68 s</strong> for 22 requests. Two ordinary v6 servers side by side took <strong>8.44 s</strong>.</span></div>

With only two GPUs, the prompt GPU has nothing to do between arrivals, and the copies cost time. The split makes more sense in a large cluster, where you can choose how many GPUs do each job. We go back to one GPU.

## v7 · Kernel fusion and CUDA graphs

<p class="sec-sub">Stop feeding the GPU in crumbs.</p>

The CPU runs our Python code, and for every operation it tells the GPU to start a kernel. With 128 users, one decode pass in v5 started **1,610 kernels**. Each start costs CPU time. Each small kernel also fetches its input from GPU memory and writes its result back, only for the next one to fetch it again.

v7 attacks this in three ways: do several multiplications in one, join small steps into one kernel (**kernel fusion**), and record the whole pass so that it can be started with a single call (**CUDA graphs**).

<iframe class="viz-frame" src="assets/llm-serving/#v7" title="v7 · Kernel fusion and CUDA graphs: step-through diagram" loading="lazy" style="height:497px"></iframe>

<div class="impl-box">
<div class="impl-title">How to build v7</div>

<div class="impl-sub">1. Packed QKV projection</div>

Queries, keys and values are the same input multiplied by three weight matrices. Stack the matrices and one multiplication does it all.

```python
# Once, when the model loads: stack the three weight matrices.
W_qkv = torch.cat([W_q, W_k, W_v])
sizes = [len(W_q), len(W_k), len(W_v)]

def make_qkv(x):
    # One multiply instead of three, then cut the result apart.
    return linear(x, W_qkv).split(sizes, dim=-1)
```

<div class="impl-sub">2. Kernel fusion</div>

After every layer’s attention and feed-forward part, the model adds the result to a running total and rescales it:

```python
# As written, each operation is its own small GPU program that
# reads its input from memory and writes its result back.
def add_and_norm(x, change, scale):
    x = x + change
    size = torch.sqrt((x * x).mean(-1, keepdim=True) + EPS)
    return x, x / size * scale
```

FlashInfer offers all of this as one kernel, `fused_add_rmsnorm`. It fetches from memory once and writes back once.

<div class="impl-sub">3. CUDA graphs</div>

A recording repeats the exact same kernels on the exact same memory addresses. So the inputs have to stay in one place, and we need one recording per batch size. We keep 13 sizes, from 1 to 128, and round up.

```python
recordings = {}  # one per batch size

def decode(batch):
    # 5 requests use the size-8 recording, with 3 filler rows.
    size = min(s for s in SIZES if s >= len(batch))
    rows = batch + [FILLER] * (size - len(batch))

    if size not in recordings:
        inputs = Inputs(size)  # GPU memory that never moves
        inputs.load(rows)
        recordings[size] = inputs, record(model, inputs)

    inputs, recording = recordings[size]
    inputs.load(rows)          # new data, same addresses
    return recording.replay()[:len(batch)]
```

<div class="impl-sub">Common pitfalls</div>

- **Keep the running total.** The next layer needs both results of `add_and_norm`: the rescaled numbers as its input, and the plain total to add to.
- **Give filler rows a page of their own.** They write keys and values like everyone else, and must not overwrite a real user’s.

</div>

One surprise: joined kernels round numbers slightly differently. When two tokens are almost tied, that can change which one wins, and the rest of the reply follows. In a check with 128 requests, 56 replies differed from v5’s at some point. This is rounding, not a bug, but it means you can’t test these kernels by comparing long replies word for word.

Full code: [`fused.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/kernels/fused.py) and [`decode_graphs.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/kernels/decode_graphs.py#L122)

<div class="gpu-stat"><span class="stat-tag">v7 · 128 requests, decode only</span><span>Steps 1 and 2 cut the kernels per pass from 1,610 to 613, and the time per pass from <strong>33.9 to 29.2 ms</strong>. We measure step 3 after v8, below.</span></div>

**How low could it go?** One pass has to fetch the weights (15 GB, since the other 1 GB is a lookup table that is barely read) and everything cached for the 128 users (about 195,000 tokens, or 25.6 GB). At the H100’s top memory speed of 3.35 TB per second, that takes at least **12.1 ms**. We are at more than twice that. Much of the gap has a simple cause: between passes, the GPU is waiting for the CPU.

## v8 · Batched sampling and CPU–GPU overlap

<p class="sec-sub">Start the next pass first. Do the paperwork while it runs.</p>

After each pass there are chores: pick a token for each user, see who is finished, turn tokens into text, send the text. In v7 the GPU stands still during all of them. Yet the next pass needs only two things: the chosen tokens, and who is still running.

v8 changes three things. The GPU picks all 128 tokens in one go, instead of the CPU asking for them one by one (**batched sampling**). The CPU starts the next pass before it sends any text, so CPU and GPU work **overlap**. And the web server moves to a separate process, so it no longer competes with the engine for Python’s time.

<iframe class="viz-frame" src="assets/llm-serving/#v8" title="v8 · Batched sampling and CPU–GPU overlap: step-through diagram" loading="lazy" style="height:380px"></iframe>

<div class="impl-box">
<div class="impl-title">How to build v8</div>

```python
def engine_loop(batch):
    work = launch(batch)      # returns at once, the GPU is busy
    while batch:
        tokens = work.wait()  # the only wait: one ID per request

        # Do only what the next pass needs, then start it.
        next_batch = update(batch, tokens)
        if next_batch:
            work = launch(next_batch)

        # The GPU is busy again. Now there is time to send text.
        send(batch, tokens)
        batch = next_batch
```

`launch` starts a pass and has the GPU pick the best token for every row. `update` adds the new tokens, drops finished requests, and reserves pages for the next pass.

<div class="impl-sub">Common pitfalls</div>

- **Send to the old batch.** A request that just finished is missing from `next_batch`, but its last token still has to go out.
- **Send only token numbers from this loop.** The web server process turns them into text.

</div>

<figure class="chart-card" aria-label="Time per decode pass from v5 to v8">
<div class="chart-title">Time per decode pass, 128 requests (ms, lower is better)</div>
<div class="hbar"><span><b>v5</b> </span><div class="hbar-track"><div class="hbar-fill" style="width:100.00%"></div><span class="hbar-limit" style="left:35.69%"></span></div><span class="hbar-val">33.9</span></div>
<div class="hbar"><span><b>+ v7</b> stacked and joined kernels</span><div class="hbar-track"><div class="hbar-fill" style="width:86.14%"></div><span class="hbar-limit" style="left:35.69%"></span></div><span class="hbar-val">29.2</span></div>
<div class="hbar"><span><b>+ v8</b> CPU out of the way</span><div class="hbar-track"><div class="hbar-fill" style="width:56.64%"></div><span class="hbar-limit" style="left:35.69%"></span></div><span class="hbar-val">19.2</span></div>
<div class="hbar"><span><b>+ v7</b> recorded passes</span><div class="hbar-track"><div class="hbar-fill" style="width:53.69%"></div><span class="hbar-limit" style="left:35.69%"></span></div><span class="hbar-val">18.2</span></div>
<figcaption>Each bar includes the changes above it. Recording is part of v7, but we switched it on last to measure it without the CPU delays that v8 removes. The dashed line is the 12.1 ms memory limit.</figcaption>
</figure>

Getting the CPU out of the way saved 10 ms per pass, more than everything in v7 put together (under 6 ms). Moving the web server out of the engine’s process mattered even more under real traffic. On one test machine, that change alone took v9 from **3,193 to 5,099 tokens/s**. How much you gain depends on the CPU.

<details>
<summary>Profile of one decode pass</summary>
<p>To see each part, we measured again and made the CPU and GPU wait for each other after every part. That adds time, so the totals are higher than in the chart above.</p>
<figure class="chart-card" aria-label="Synchronized step profile comparing v5 with v7 plus v8">
<div class="viz-legend"><span class="viz-legend-item"><span class="viz-swatch fill-cpu"></span>CPU working</span><span class="viz-legend-item"><span class="viz-swatch fill-used"></span>GPU working</span><span class="viz-legend-item"><span class="viz-swatch fill-empty"></span>waiting</span></div>
<div class="prof"><div class="occ-head"><b>v5</b><span>37.2 ms</span></div><div class="prof-row"><span>CPU</span><div class="prof-track"><span class="fill-cpu" style="left:0.00%;width:12.15%">prep</span><span class="fill-cpu" style="left:12.15%;width:39.20%">start kernels</span><span class="fill-empty" style="left:51.35%;width:16.38%">wait</span><span class="fill-cpu" style="left:67.72%;width:17.62%">pick</span><span class="fill-cpu" style="left:85.35%;width:7.75%"></span></div></div><div class="prof-row"><span>GPU</span><div class="prof-track"><span class="fill-used" style="left:12.15%;width:55.50%">one pass</span></div></div></div><div class="prof"><div class="occ-head"><b>v8, with recording</b><span>20.3 ms</span></div><div class="prof-row"><span>CPU</span><div class="prof-track"><span class="fill-cpu" style="left:0.00%;width:1.72%"></span><span class="fill-cpu" style="left:1.72%;width:2.83%"></span><span class="fill-empty" style="left:4.55%;width:41.15%">wait</span><span class="fill-cpu" style="left:45.70%;width:4.97%"></span></div></div><div class="prof-row"><span>GPU</span><div class="prof-track"><span class="fill-used" style="left:1.72%;width:43.87%">one pass</span></div></div><div class="axis"><span>0</span><span>10</span><span>20</span><span>30</span><span>40 ms</span></div></div>
</figure>
<div class="table-container">
<table>
<thead><tr><th>CPU work in one pass</th><th class="num">v5</th><th class="num">v8, with recording</th></tr></thead>
<tbody>
<tr><td>Prepare the inputs</td><td class="num">4.9 ms</td><td class="num">0.7 ms</td></tr>
<tr><td>Start the kernels</td><td class="num">15.7 ms</td><td class="num">1.1 ms</td></tr>
<tr><td>Pick the tokens</td><td class="num">7.0 ms</td><td class="num">0.2 ms</td></tr>
<tr><td>Make text and send it</td><td class="num">3.1 ms</td><td class="num">1.8 ms</td></tr>
</tbody>
</table>
</div>
</details>

Full code: [`batching.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/engines/batching.py#L45) and [`sampler.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/engines/sampler.py)

<div class="gpu-stat"><span class="stat-tag">v8 · 128 requests, decode only</span><span>With the recording switched on, <strong>18.2 ms per pass</strong>, down from 33.9 ms in v5. The limit is 12.1 ms.</span></div>

Decode is now in good shape, so we turn to prefill. The best way to speed it up is to skip it.

## v9 · Hash-based prefix caching

<p class="sec-sub">When two prompts start the same way, read the shared part once.</p>

Chat prompts repeat themselves. Every conversation with an assistant starts with the same instructions, and every follow-up question brings the whole conversation along again. A token’s key and value depend only on that token and the ones before it. So if two prompts start with the same text, that part of the cache is the same too, and both can use the same pages.

To find pages again, give each full page a name computed from its text *and all the text before it* (a hash). Same name means same history, so the page can be shared. The diagram uses pages of 4 tokens.

<iframe class="viz-frame" src="assets/llm-serving/#v9" title="v9 · Hash-based prefix caching: step-through diagram" loading="lazy" style="height:388px"></iframe>

<div class="impl-box">
<div class="impl-title">How to build v9</div>

<div class="impl-sub">Prefix lookup</div>

```python
def page_names(tokens):
    # Name each full page after its tokens and all before them.
    name = b""
    for end in range(PAGE_SIZE, len(tokens) + 1, PAGE_SIZE):
        name = hash_of(name, tokens[end - PAGE_SIZE:end])
        yield name

def reuse_prefix(request):
    # Skip the last token: the model needs something to read.
    for name in page_names(request.new_tokens[:-1]):
        if name not in saved:
            break
        saved.move_to_end(name)  # mark as recently used
        page = saved[name]
        users[page] += 1
        request.pages.append(page)
    request.cached = len(request.pages) * PAGE_SIZE
    request.new_tokens = request.new_tokens[request.cached:]
```

`saved` is an `OrderedDict` from names to pages, stalest first. `users` counts how many running requests hold each page.

<div class="impl-sub">Saving pages and LRU eviction</div>

```python
def save_pages(request):
    # After each pass: remember every page that is now full.
    tokens = (request.prompt + request.output)[:request.cached]
    for name, page in zip(page_names(tokens), request.pages):
        saved.setdefault(name, page)

def let_go(page):
    users[page] -= 1
    if users[page] == 0 and page not in saved.values():
        free_pages.append(page)

def forget_one():
    # Memory is full: drop the stalest page nobody is using.
    for name, page in saved.items():
        if users[page] == 0:
            del saved[name]
            free_pages.append(page)
            return True
    return False
```

`forget_one` drops the page that was used longest ago (least recently used, or **LRU**). To wire it all in: call `reuse_prefix` when a request leaves the line, and `save_pages` in v6’s `run_round`, right after `cached` goes up. Let `release` call `let_go` for each page. In `grow`, call `forget_one` while there are too few free pages, and set `users[page] = 1` for each page handed out.

<div class="impl-sub">Common pitfalls</div>

- **A finished request doesn’t free its saved pages.** That is the point: the next request may want them. They are reused only when memory runs short.
- **Share only full pages.** A half-full page is still being written to by its owner.

</div>

With 128 chats that share 1,000 tokens of instructions, this saves almost 16 GiB of memory, as well as the time to read the same text 127 more times.

Full code: [`prefix_cache.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/paged/prefix_cache.py#L43)

<div class="gpu-stat"><span class="stat-tag">v9 · final test</span><span><strong>6,249 tokens/s</strong> for 128 users. Half of all replies start within 60 ms. This is a different and heavier test than the one for v0 to v5.</span></div>

## v10 · Radix tree prefix caching

<p class="sec-sub">Share text up to the exact token where two prompts part.</p>

v9 shares only whole pages. If two prompts part in the middle of a page, the matching tokens on that page are read again. [SGLang](https://arxiv.org/abs/2312.07104) avoids this by storing the saved text in a **radix tree**: shared beginnings are stored once, and the tree branches where texts differ. v10 does the same, in place of v9’s names.

The matching half of a page can’t be shared directly, because the new request has to write its own tokens in the other half. So v10 copies the matching slots to a fresh page, which is called **copy-on-write**.

<iframe class="viz-frame" src="assets/llm-serving/#v10" title="v10 · Radix tree prefix caching: step-through diagram" loading="lazy" style="height:526px"></iframe>

<div class="impl-box">
<div class="impl-title">How to build v10</div>

<div class="impl-sub">Longest prefix match</div>

Each node in the tree holds a stretch of `text`, its `children` (looked up by their first token), and the `pages` from the start of the text up to this node’s end.

```python
def longest_match(tokens):
    # Walk down the tree for as long as the text agrees.
    node, matched = root, 0
    while tokens[matched:] and tokens[matched] in node.children:
        node = node.children[tokens[matched]]
        same = count_same(node.text, tokens[matched:])
        matched += same
        if same < len(node.text):
            break
    return matched, node.pages[:ceil(matched / PAGE_SIZE)]
```

<div class="impl-sub">Page sharing and copy-on-write</div>

```python
def reuse_prefix(request):
    matched, pages = longest_match(request.new_tokens[:-1])
    full, extra = divmod(matched, PAGE_SIZE)

    for page in pages[:full]:  # full pages: share, as in v9
        users[page] += 1
        request.pages.append(page)
    request.cached = full * PAGE_SIZE

    if extra:                  # part of a page: copy that part
        source = pages[full]
        users[source] += 1     # keep it alive while we copy
        if grow(request, matched):
            copy_slots(source, request.pages[-1], extra)
            request.cached = matched
        let_go(source)
    request.new_tokens = request.new_tokens[request.cached:]
```

To save a finished text, walk down the tree the same way. Where the new text leaves an old branch, cut that branch in two and hang both endings below the cut. To free memory, remove the stalest ending first.

<div class="impl-sub">Common pitfalls</div>

- **Hold on to the page you copy from.** `grow` may clear out old pages to make room, and without the `users` count it could take that very page.
- **Let go of it properly.** If it was cleared from the tree in the meantime, nobody else will ever free it. `let_go` checks for that.

</div>

Full code: [`prefix_cache.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/paged/prefix_cache.py#L178) and [`scheduler.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/paged/scheduler.py#L217)

<div class="gpu-stat"><span class="stat-tag">v10 · final test</span><span><strong>6,181 tokens/s</strong>, 1% less than v9. The slowest 1% of replies start a little sooner (484 ms, against 507 ms).</span></div>

With pages of 16 tokens, the tree saves at most 15 tokens of reading per request. On this traffic that didn’t make up for the extra work.

## v11 · Speculative decoding

<p class="sec-sub">Guess the next few tokens, then check all the guesses in one pass.</p>

Decode fetches all the weights to produce a single token per user. But the model gives scores after *every* token it reads. So if we could guess the next four tokens, one pass could check all of them. The guesses are called **draft tokens**. Right guesses are free tokens. At the first wrong one, we take the model’s own choice and drop the rest. Apart from rounding, the output is the same as without guessing. This is [speculative decoding](https://arxiv.org/abs/2211.17192).

Guesses can come from a second, smaller model. We use a cheaper trick called [prompt lookup](https://github.com/apoorvumang/prompt-lookup-decoding): find where the last few tokens appeared earlier in the chat, and guess that the same words follow again.

<iframe class="viz-frame" src="assets/llm-serving/#v11" title="v11 · Speculative decoding: step-through diagram" loading="lazy" style="height:526px"></iframe>

<div class="impl-box">
<div class="impl-title">How to build v11</div>

<div class="impl-sub">Drafting with prompt lookup</div>

```python
def guess_next(text, count):
    # Find an earlier copy of the last few tokens and guess
    # that whatever came after it will come again.
    for size in (4, 3, 2, 1):
        ending = text[-size:]
        for start in reversed(range(len(text) - size)):
            after = start + size
            if text[start:after] == ending:
                return text[after:after + count]
    return []
```

<div class="impl-sub">Verifying the draft tokens</div>

```python
def speculate(request):
    # Leave room for the model's own token after the guesses.
    left = request.max_new_tokens - len(request.output)
    text = request.prompt + request.output
    guesses = guess_next(text, min(MAX_GUESSES, left - 1))
    if not grow(request, request.cached + 1 + len(guesses)):
        guesses = []  # room for 1 token is always reserved

    # One pass gives the model's own pick after every input.
    scores = model(request, request.new_tokens + guesses)
    picks = [argmax(row) for row in scores]
    for i, pick in enumerate(picks):
        request.emit(pick)    # always the model's own choice
        request.cached += 1   # input i was right, keep its KV
        if request.done or i == len(guesses):
            break
        if pick != guesses[i]:
            break             # the rest followed a wrong guess
    request.new_tokens = [pick]
```

Here `model` returns a row of scores for every token it reads, instead of only the last. The code shows one request. The real server checks the whole batch in one pass.

<div class="impl-sub">Common pitfalls</div>

- **Wrong guesses leave data in the cache.** There is no need to erase it. `cached` stops before it, and the next pass writes over it.
- **Watch the reply limit.** Four right guesses produce five tokens, because the model adds its own after them.

</div>

Full code: [`speculation.py`](https://github.com/prabhavag/llm-serving-benchmarking/blob/608ccb9f392d37a8800ef2f2d3e442c7a0fa805b/server/paged/speculation.py#L93)

<div class="gpu-stat"><span class="stat-tag">v11 · 128 users, one minute</span><span>Only <strong>21% of the guesses</strong> were right, and throughput <strong>fell from 6,121 to 5,468 tokens/s</strong>.</span></div>

Guessing pays when reading a few more tokens costs almost nothing, as with a single user. With 128 users, the guesses raised the average pass from 128 tokens to about 336. Four in five guesses were wrong, so that cost more than it saved. A small test with up to 8 requests at once came out slightly slower too (308 against 320 tokens/s). On text that repeats itself more, such as code edits, the result could be different. We didn’t test that.

## Results: comparison with vLLM and SGLang

<p class="sec-sub">The same chat traffic, one H100, 128 users at once.</p>

v9 sent **5.8% more tokens per second than vLLM** and **10.4% more than SGLang**. vLLM was better in the worst case: 99% of its replies started within 363 ms (the **p99**), against 507 ms for v9. For the typical reply (the median, or **p50**), SGLang and v9 were level, at 59 and 60 ms.

<div class="results-grid" role="region" aria-label="Four-engine benchmark comparison across four metrics">
<div class="metric-card"><div class="metric-head"><span class="metric-name">Throughput</span><span class="metric-dir">tokens/s, higher is better</span></div><div class="metric-row best"><span>v9</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:100.0%"></div></div><span class="metric-val">6,249</span></div><div class="metric-row"><span>v10</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:98.9%"></div></div><span class="metric-val">6,181</span></div><div class="metric-row"><span>vLLM</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:94.5%"></div></div><span class="metric-val">5,904</span></div><div class="metric-row"><span>SGLang</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:90.6%"></div></div><span class="metric-val">5,659</span></div><p class="metric-note">All tokens sent, added up over the 128 users.</p></div>
<div class="metric-card"><div class="metric-head"><span class="metric-name">Goodput</span><span class="metric-dir">requests/s, higher is better</span></div><div class="metric-row best"><span>v9</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:100.0%"></div></div><span class="metric-val">36.53</span></div><div class="metric-row"><span>v10</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:98.9%"></div></div><span class="metric-val">36.14</span></div><div class="metric-row"><span>vLLM</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:95.3%"></div></div><span class="metric-val">34.80</span></div><div class="metric-row"><span>SGLang</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:91.0%"></div></div><span class="metric-val">33.26</span></div><p class="metric-note">Requests with a TTFT of at most 1 second and a TPOT of at most 50 ms.</p></div>
<div class="metric-card"><div class="metric-head"><span class="metric-name">TTFT, p50</span><span class="metric-dir">ms, lower is better</span></div><div class="metric-row best"><span>v9</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:87.0%"></div></div><span class="metric-val">60</span></div><div class="metric-row"><span>v10</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:91.3%"></div></div><span class="metric-val">63</span></div><div class="metric-row"><span>vLLM</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:100.0%"></div></div><span class="metric-val">69</span></div><div class="metric-row best"><span>SGLang</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:85.5%"></div></div><span class="metric-val">59</span></div><p class="metric-note">Half of all replies start within this time.</p></div>
<div class="metric-card"><div class="metric-head"><span class="metric-name">TTFT, p99</span><span class="metric-dir">ms, lower is better</span></div><div class="metric-row"><span>v9</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:100.0%"></div></div><span class="metric-val">507</span></div><div class="metric-row"><span>v10</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:95.5%"></div></div><span class="metric-val">484</span></div><div class="metric-row best"><span>vLLM</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:71.6%"></div></div><span class="metric-val">363</span></div><div class="metric-row"><span>SGLang</span><div class="metric-bar-bg"><div class="metric-bar-fill" style="width:90.9%"></div></div><span class="metric-val">461</span></div><p class="metric-note">99% of all replies start within this time.</p></div>
</div>

<div class="table-container">
<table>
<thead><tr><th>Server</th><th class="num">Throughput,<br>tokens/s</th><th class="num">TTFT, ms<br>p50 / p99</th><th class="num">TPOT, ms<br>mean / p99</th><th class="num">Goodput,<br>requests/s</th></tr></thead>
<tbody>
<tr><td>v9</td><td class="num"><strong>6,249</strong></td><td class="num">60 / 507</td><td class="num"><strong>20.4</strong> / 31.3</td><td class="num"><strong>36.53</strong></td></tr>
<tr><td>v10</td><td class="num">6,181</td><td class="num">63 / 484</td><td class="num">20.6 / 32.2</td><td class="num">36.14</td></tr>
<tr><td>vLLM 0.11.0</td><td class="num">5,904</td><td class="num">69 / <strong>363</strong></td><td class="num">21.3 / <strong>29.2</strong></td><td class="num">34.80</td></tr>
<tr><td>SGLang 0.5.4.post3</td><td class="num">5,659</td><td class="num"><strong>59</strong> / 461</td><td class="num">22.7 / 36.1</td><td class="num">33.26</td></tr>
</tbody>
</table>
</div>

What this does and doesn’t show: it is one model, one GPU and one kind of traffic, and we tuned our server on that same traffic. vLLM and SGLang support many models, many settings and many GPUs. A small program that does one thing can skip a lot of work, which probably explains much of our lead. We haven’t looked into why vLLM’s slowest replies start sooner.

### Benchmarking methodology

**All tests.** Every server gets prompts that are already turned into token numbers, always picks the top token (greedy decoding), and writes the same fixed number of tokens for each request. So they all do the same work.

**Early test (v0 to v5, with vLLM for reference):**

- **Traffic:** a replay of 6,000 requests, sent at 4 per second for 180 s, whether or not the server keeps up. We ran it twice.
- **Requests at once:** one for v0 and v1, up to eight for the others.
- **KV cache:** 8 GiB for v4 and v5 (4,096 pages of 16 tokens). Prefix caching was off.

**Final test (v9, v10, vLLM and SGLang):**

- **Traffic:** 31,732 chat requests with text from LMSYS-Chat-1M. Start times follow a trace from Azure, and the pauses between a user’s messages follow WildChat. 73% belong to conversations with several turns. Each conversation starts with one of six system prompts of about 1,000 tokens.
- **Prompt length:** 1,162 tokens at the median, 2,033 at p90 and 3,812 at p99. (90% of prompts are no longer than the p90, and 99% no longer than the p99.)
- **Reply length:** 124 tokens at the median, 392 at p90 and 609 at p99.
- **Users:** 128 at once. Each sends the next request as soon as the last one is answered. A follow-up question waits for the answer before it.
- **Settings, the same for all four:** 40 GiB of KV cache (20,480 pages of 16 tokens), prefix caching on, and at most 8,192 tokens per pass.
- **Timing:** after a 10 s start and a 30 s warm-up, we measured for 180 s, then gave open requests up to 60 s to finish. We did this twice. The two runs of each server agreed within 0.5%.
- **What counts:** throughput counts every token sent in the measured time. TTFT and TPOT count requests that both started and finished in it. Requests still running at the end of it don’t count towards goodput.

<details>
<summary>Reproducing the benchmark</summary>

The numbers above come from commit `e18d76b`. The code links in this post point to the later commit `608ccb9`. The traffic file has the SHA-256 checksum `88769297e8b6d64c4b77e3fcecb61af406af5c9ef0f1623decd6c3c378ace532`. The repository’s README explains how to get the model, build the traffic file and install vLLM and SGLang.

```bash
# 1. Run all four engines (--prefix-caching enables it on vLLM/SGLang)
python -m bench.experiment \
  --manifest data/replay-production.jsonl \
  --model "$MODEL_SNAPSHOT" \
  --vllm-python "$VLLM_PYTHON" --sglang-python "$SGLANG_PYTHON" \
  --variants v9 v10-radix vllm sglang --prefix-caching \
  --concurrency 128 --ramp 10 --warmup-seconds 30 \
  --seconds 180 --drain 60 --repeats 2 \
  --output results/four-engines

# 2. Pool the two repeats into summary tables
python -m bench.report results/four-engines \
  --output results/four-engines-report
```

</details>

## Takeaways

**Test everything against v0.** It is slow but hard to get wrong. Every later version should write the same tokens, so run both on a tiny model on a CPU and compare. It takes seconds. Make sure the test reaches the rare cases: memory running out in the middle of a reply, two prompts that part in the middle of a page, a request that ends on its first token. On a GPU, compare scores with a small tolerance instead, because rounding can flip a close call.

**Measure every step, because some will let you down.** Batching, attention that reads pages in place, and keeping the GPU busy brought the big gains. Paging alone made the server slower until attention could keep up. The second GPU, the tree and the guessing each remove some work, but on our traffic they added as much or more. At every version it helped to ask: which work went away, and what took its place?

All versions are in [the repository](https://github.com/prabhavag/llm-serving-benchmarking): the engine in [`server/`](https://github.com/prabhavag/llm-serving-benchmarking/tree/main/server), the checks in [`tests/`](https://github.com/prabhavag/llm-serving-benchmarking/tree/main/tests), and the speed tests in [`bench/`](https://github.com/prabhavag/llm-serving-benchmarking/tree/main/bench).

<details>
<summary>References and further reading</summary>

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

</details>
