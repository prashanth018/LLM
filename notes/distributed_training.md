# Distributed Training

- It's easier to talk about an LLM input as a volume of tokens per batch i.e., `b * seq`. Usual size is 4-60 million tokens per batch.
- DeepSeek was trained with a batch size of ~60M tokens for 14 trillion tokens.
- Memory is used for model weights, model gradients, optimizer states, activations that are needed to compute the gradients.
- The general training cycle is: forward pass (computes activations), backward pass (updates gradients), optimizer step (updates model weights).
- When you profile, forward pass computes all the activations. These activations are used for updating weights later. Therefore, these activations are preserved. For example, say, `Y = X * W` where `W` is the learnable weight matrix. Gradient `dL/dW = dL/dY * dY/dW` i.e., `dL/dW = X.T * dL/dY`. Therefore we preserve `X` along the path.
- For a Transformer, these activations include the FFN layer coefficient matrix; the pre-attention matrix that is split into Q,K,V; the quadratic attention matrix that is of size `seq * seq` etc., All these matrices are preseved in the memory during the forward pass and this builds up memory.
- Total number of params in a GPT: `N = h * v + L * (12*h^2 + 13*h) + 2*h`. Where `L` is the number of layers, `h` is the hidden dim, `v` is the vocab size.
    - `h * v`: token embedding, shared with the output head (weight tying). Without tying it's `2 * h * v`.
    - `12*h^2` per layer: Q,K,V projections `3h^2` (output is `3h` dim, chunked into Q,K,V before the head split) + output projection before MHA output `h^2` (to mix the heads) + FFN upsize `4h^2` + FFN downsize `4h^2`.
    - `13*h` per layer: biases on every linear layer (`3h` QKV + `h` out + `4h` FFN up + `h` FFN down = `9h`) + 2 LayerNorms with γ and β each (`2 * 2h`).
    - `2*h`: the final LayerNorm before the output head.
- Assuming a fp32, memory footprint for a typical model is:
    - `m_params = 4N`
    - `m_grads = 4N`
    - `m_optim = (4 + 4) * N` (optim needs moment 1 and moment 2)
- Assuming a mixed precision, bf16, memory footprint for a typical model is:
    - `m_params = 2N`
    - `m_grads = 2N`
    - `m_params_fp32 = 4N`
    - `m_optim = (4 + 4) * N` (optim needs moment 1 and moment 2)

Note on why mixed precision: a weight update is `lr × grad`, which is tiny, something like 0.0001. So, we multiply the learning rate with the master grad copy and then cast that to bf16 to update the weights. Note that mixed precision training saves nothing over full precision training but the inference and training are 2x faster.

- There is a complex formula for memory requirement for activation weights. Not including it here. In short, memory footprint scales linearly with batch size and scales quadratically with seq length. This means the activation memory is the part that will blow up when we increase our batch size or train with longer sequences.
- For Llama models, increasing context length with batch size = 1 blows up activation weights quadratically. For large numbers of input tokens (i.e., large batch sizes/sequences), activations become by far the largest memory burden.

    ![alt text](media/llama3-activation-memory-vs-seq-len.png)
- Activation recomputation: Say, we have `Y = X * W` and we need to compute gradient to update `W`. We could either store `X` or we could recompute `X`. In Transformers, paper figured that discarding MHA internals and recomputing it saves 70% memory with only 2.7% extra compute cost with everything else (FFN, LayerNorms etc.,) intact in the memory!! This is called "selective approach".
- Gradient checkpointing: Save activations (`X`s) at the start of the block and drop everything else inside the blocks from memory. When the backward pass reaches layer 11, rerun the forward pass for that one block from its saved input, get `X`, compute the gradients, and free that memory. Then move on to layer 10. Below figure describes it the best. 'Checkpoint' in the sense, we recompute from the nearest checkpoint.. in this case, the start of block 11 is the nearest checkpoint.

    ![alt text](media/gradient-checkpointing.png)
- HFU >= MFU. MFU is the bareminimum computation needed to execute forward + backward pass successfully. HFU is MFU + computation needed to recompute the attention matrices (or any other intermediary matrices disposed). If we have small GPUs for the model we are training then expect HFU to be considerably higher than MFU. As GPUs tend to accommodate intermediary matrices, HFU will tend to → MFU.

General theme from here on:
- We improve GPU utilization if we overlap the CPU usage with HBM wait time.
- Aim to have Tensor Cores used more than CUDA cores i.e., bucket the matrices to max out per-GPU Tensor Core utilization before calling collective.

## Data parallelism
In DP, each GPU gets its own copy of model. A node contains 8 GPUs. Inter-node communication is pretty fast. They are connected with interconnects. Generally, each GPU runs a micro-batch. 1 batch can be of size 16. A micro-batch can be of size 2 and a batch could be spread across a node. This enables faster training of the batch.

Approach:
- Naive DP: Do a forward. Then do a full backward. Full backward populates the gradients. Then send the gradients across to other GPUs like in the below Gantt chart. This operation is called AllReduce. It sends its copy and gathers the copies from other instances and averages it based on the world size. Then runs and optimizer and loop goes on. This is clearly inefficient. Why wait for backward of all the layers to be completed?

    ![alt text](media/dp-naive-allreduce-gantt.png)
- Overlap gradient sync with backward pass: After we are done with computing the layer 2's gradients and while we are yet to complete the computation of layer 1 and 0's gradient, we work on AllReduce for layer 2. We get the weights from all the GPUs in the node. Once we get the last set of weights the GPU will update the gradients. Also, the hooks are triggered immediately. These hooks are per parameter and they don't wait for the layer's computation to complete.

    ![alt text](media/dp-overlap-allreduce-per-param-gantt.png)
- Bucketing: It is often inefficient to hook the reduce to each parameter (kinda streaming the gradients). This is because we want to use the Tensor Cores for huge matmuls to maximize the efficiency. Therefore we wait until the gradients to be scattered are bucketed, and once filled, we dispatch them to leverage the Tensor Cores.

    ![alt text](media/dp-bucketed-allreduce-gantt.png)
- Using gradient accumulation: Imagine a batch of 16 and a minibatch of 2. If we ran the above bucket logic on a node of 4 GPUs, we'd basically be keeping the interconnect lines busy after each forward/backward pass.. btw, in this case you'd need 8 GPUs to retain `gbs=16`. Instead, we could gradient accumulate 2 passes for each GPU (i.e., 2 microbatches) and then trigger an AllReduce at the start of 2nd pass. This essentially means, `bs = gbs = mbs * grad_acc_steps * dp`. `dp` is the total number of instances with copy.

Given a targeted global batch size, we can thus trade gradient accumulation steps for data-parallel processes to speed up training.

In practice, we tend to maximize the data-parallel size (number of instances) over gradient accumulation as much as possible since data parallelism is inherently parallel, unlike the sequential nature of gradient accumulation. Gradient accumulation is then added on top of data parallelism to achieve the target global batch size, when scaling data parallelism alone is not sufficient before you run out of GPUs.

### Example
Let's say we want to train a recent model with a gbs of 4M tokens and a sequence length of 4k. Our batch size will thus be 1,024 samples (we pick the closest power of 2). Let's assume we observe that a single GPU can only fit `mbs=2` in memory, and we have 128 GPUs available for training. This means with 4 gradient accumulation steps, we'll achieve our goal of 1,024 samples or 4M tokens per training step. Now, what if we suddenly have 512 GPUs available? We can achieve the same gbs by keeping `mbs=2` and setting the number of gradient accumulation steps to 1, which will result in faster training!

## Intuition behind the AllReduce mechanism
Intuition behind why AllReduce uses a ring mechanism with `2 * (N - 1)` hops. Imagine below case to start with:
- GPU 0 starts with: `[10, 20, 30]`
- GPU 1 starts with: `[ 1,  2,  3]`
- GPU 2 starts with: `[ 4,  5,  6]`

### How it works
- Each worker splits its data tensor into N equal chunks (assuming there are N GPUs) and communicates only with its left and right neighbors, running two sequential phases of N - 1 steps.
- Phase 1 (ReduceScatter i.e., Reduce-Share): Lasts N-1 hops (2 in this case).
    - Hop 1:
        - GPU 0 sends 10 → GPU 1, which immediately adds 1 + 10 = 11
        - GPU 1 sends 2 → GPU 2, which immediately adds 5 + 2 = 7
        - GPU 2 sends 6 → GPU 0, which immediately adds 30 + 6 = 36
    - Hop 2:
        - GPU 1 sends 11 → GPU 2, which immediately adds 4 + 11 = 15 (chunk 0 done!)
        - GPU 2 sends 7 → GPU 0, which immediately adds 20 + 7 = 27 (chunk 1 done!)
        - GPU 0 sends 36 → GPU 1, which immediately adds 3 + 36 = 39 (chunk 2 done!)
- Phase 2 (AllGather i.e., Share only): Lasts N-1 hops (2 in this case). Each GPU sends its S/N sized completed chunk to the GPU on its right.
    - In N-1 hops, all GPUs will have all the shards.

Latency:
- Phase 1: 1S bandwidth usage per GPU
- Phase 2: 1S bandwidth usage per GPU

Note: Why not just broadcast in phase 2? Broadcasting S/N sized chunk from 1 GPU to all the GPUs at once will choke the switches. Mind you, all the other GPUs would also be trying to simultaneously broadcast at the same time. There is an optimal algorithm though that uses tree/doubling algorithm (refer Rabenseifner's algorithm for more details).

### Latency
Now that we understand the mechanism, below is the graph of throughput scaling with DP. Why is the throughput falling as we scale?

![alt text](media/dp-throughput-memory-scaling.png)

Key facts to recollect:
- A node generally contains 8 GPUs.
- Intra-node comms is pretty fast.
- Inter-node comms is relatively slow.
- Scaling to, say, 512 GPUs means lot of the DP instances are sitting outside a node. This means some of the hops are going to be inter-node which will which drive up the latency.
- Also, if we are gonna use 512 GPUs, we'd need 1022 hops i.e., latency grows linearly with increasing instance count.

Therefore, pure DP computes pretty fast and spends much of its time waiting for gradient sync due to network latency. This leads to a throughput drop at scale.

### Downsides of pure DP
As you can see, DP needs the full model params loaded into the memory.
- A 70B param model would need 140GB just to load the params let alone inferencing/training. That's way more than 1 H100 can handle.
- We can also see the DP's throughput drop upon scaling.

## ZeRO

Zero Redundancy Optimizer. Basically, partition optimizer state, gradient, parameter. If there are N GPUs, then each GPU will only store 1/N of the tensors in the specific GPU's memory.

### Why?
In pure DP, once we sync the gradients, each GPU still runs its own redundant `optim.step()`. `optim.step()` updates the params. Important thing here is, these are the same params across all the GPUs updated based on the same gradients and the same moment 1, moment 2 optimizer params resulting in same updates. Essentially, N times of redundant compute. Instead, why not shard the weights, optim state, gradients across each GPU and let each GPU update its own shard and only gather before forward pass for each layer?

Note: Activations can't be sharded. Activations depend on the input sequence and is different for each microbatch. There activations need to be accommodated on the specific GPU instance.

![alt text](media/zero-memory-partitioning.png)

### `optim.step()` refresher
Maintains moment 1 & moment 2 for each parameter which tracks the historic velocity and acceleration of gradient updates. Takes gradients for all the params and computes its own "right gradient", scales it with learning rate and updates the weights.

## ZeRO-1

![alt text](media/zero1-dataflow.png)

### Steps
- GPU starts with full model params loaded in the memory.
- Execute forward pass.
- Execute backward pass. This should compute the gradients for all the params.
- Execute ReduceScatter the ***gradients***. This should gather the weights for the specific shard that the specific GPU cares about. Same with all the GPUs. Latency 1S per GPU.
- Run `optim.step()`. Only updates 1/Nth of the params.
- AllGather the ***param weights*** before running the next forward pass.

### Observations
2 key observations here:
- This is very similar to vanilla DP. As we noted below, AllReduce is ReduceScatter + AllGather underneath. So effectively, we are running the optimizer step before AllGather.
- `optim.step()` runs N times faster.
- Bandwidth usage of ZeRO-1 is same as bucket DP.

### Gantt

![alt text](media/zero1-gantt.png)

From GPU utilization perspective, ZeRO-1 is worse than (I actually think its same?) bucket DP because of AllGather wait time.

## ZeRO-2

![alt text](media/zero2-dataflow.png)

Same as as ZeRO-1. Only difference is that we run ReduceScatter on the fly, layer-by-layer (or bucket-by-bucket) during the backward pass and the instant a layer's gradients are scattered, each GPU immediately frees the memory for all slices belonging to other GPUs. You can see that the gradients in the memory after ReduceScatter don't exist for non-shards.

## ZeRO-3 (FSDP)
Idea is to shard the model params as well. FSDP is similar to ZeRO-2 in every other regard except that, as we perform the forward pass and sequentially go through the layers, we retrieve the necessary parameters on demand and immediately flush them from memory when we don't need them anymore. The backward pass works the same way, just inverted in flow. This happens every layer.

### Forward pass

![alt text](media/zero3-forward-pass.png)

- We do an AllGather of the model weights.
- Do the feed forward and flush the non-shard weights.

### Backward pass

![alt text](media/zero3-backward-pass.png)

- Given that we have flushed the model weights, we'd have to do an AllGather again to compute the gradients.
- We flush the model weights. We run backward pass.
- We ReduceScatter the gradients and flush the non-shard gradients from the memory.

### Observations
- We'd need 2 AllGathers per layer, i.e., `2 * num_layers - 1` AllGather operations per training step.
- Total communication cost of 3Ψ, compared to 2Ψ for ZeRO-2.
- Optimization: We prefetch the next layer's model params while running current layer's feed forward. Similarly, we prefetch previous layer's model params while running current layer's backward step.
- At scale, we see similar latency issues in FSDP as that of DP. ***As a rule of thumb, DP shouldn’t exceed 512***.
- The final memory footprint per GPU = `(16 * numel) / N_d`. Where `N_d` is the total number of instances. So theoritically, we can drive down memory usage indefinitely at the cost of throughput.

### Why do we need an AllGather in the backward pass?
We need 2 kinds of gradients:
- One updates the weights of the layer itself.
- The other updates the inputs to the current layer that backprops to the previous layer. 

![alt text](<Screenshot 2026-11-29 at 2.14.20 AM.png>)

Outcome of equation 1 is ReduceScattered; Separately, equation 2 needs the weight matrix. We need the AllGather to compute the gradients of the layer input params.

***Now, what if the layer activations are too large to fit on a GPU? (for example, a 300B model with higher batch size and longer sequence length).***

## Tensor parallelism


## Collectives
- AllGather: Gather all shards before operation
- ReduceScatter sum: Fetches all the values from all the instances for the shard it cares about, while also scatters the values of the shards to specific instances that care about.
- AllReduce: Underneath is a ReduceScatter + AllGather
    - sum: Sum all the tensors before the operation
    - avg: Avg all the tensors before the operation

All 3 use the ring mechanism.

## Training
- Main pretraining (90%+ of tokens), train at 4k–8k sequence length. End of pretraining (context extension also called mid-training) ramps sequence length up (e.g., 8k → 32k → 128k) with long-document data on the last few percent of pretraining tokens, then carry that capability into post-training.

## Glossary
- ***Bubbles:*** A bubble is the empty gap on a GPU profiler timeline where GPUs sit idle waiting on another stage or rank to finish. 
    - For example, in Synchronous RL, Trainer GPUs sit idle waiting for the entire rollout batch to finish generating and scoring before they can run a gradient step and rollout GPUs sit idle while the trainer updates weights.
    - Even when we separate trainer GPUs and rollout GPUs so they run concurrently, bubbles still creep in if the trainer consumes trajectories faster than rollout workers produce them (buffer starvation), or if rollout engines stall during a blocking weight-sync barrier from the trainers.
- ***Stragglers:*** Stragglers is simply the slowest worker or slowest sample in a batch holding up a synchronization barrier. In LLM RL (especially reasoning/CoT training), stragglers are overwhelmingly caused by extreme sequence-length variance and slow verifiers.
    - Example: Say a rollout batch generates 1,000 completions across your cluster. 995 finish in 500 to 2,000 tokens, while 5 "straggler" prompts ramble on for 16,000+ tokens or stall waiting on a slow code-execution sandbox. Because autoregressive decoding is sequential, the GPUs handling those 5 long rollouts keep grinding away while the GPUs that already finished their short sequences sit underutilized.


## Questions
- What is this mixed precision? bp16?


## Sources 
- [Nanotron Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=profiling_gpu_compute_and_communication)
- [Async RL Training](https://huggingface.co/blog/async-rl-training-landscape)