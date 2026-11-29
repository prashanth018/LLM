Source: [Nanotron Ultra Scale](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=profiling_gpu_compute_and_communication)

- It's easier to talk about an LLM input as a volume of tokens per batch i.e., b * seq. Usual size is 4-60 million tokens per batch.
- DeepSeek was trained with a batch size of ~60M tokens for 14 trillion tokens.
- Memory is used for model weights, model gradients, optimizer states, Activations that are needed to compute the gradients. 
- The general training cycle is: forward pass (computes activations), backward pass (updates gradients), optimizer step (updates model weights).
- When you profile, forward pass computes all the activations. These activations are used for updating weights later. Therefore, these activations are preserved. For example, say, `Y = X * W` where `W` is the learnable weight matrix. Gradient `dL/dW = dL/dY * dY/dW` i.e., `dL/dW = X.T * dL/dY`. Therefore we preserve `X` along the path. 
- For a Transformer, these activations include the FFN layer coefficient matrix; the pre-attention matrix that is split into Q,K,V; the quadratic attention matrix that is of size seq * seq etc., All these matrices are preseved in the memory during the forward pass and this builds up memory. 
- Total number of params in a GPT: `N = h * v + L * (12*h^2 + 13*h) + 2*h`. Where L is the number of layers, h is the hidden dim, v is the vocab size.
    - `h * v`: token embedding, shared with the output head (weight tying). Without tying it's `2 * h * v`.
    - `12*h^2` per layer: Q,K,V projections `3h^2` (output is `3h` dim, chunked into Q,K,V before the head split) + output projection before MHA output `h^2` (to mix the heads) + FFN upsize `4h^2` + FFN downsize `4h^2`.
    - `13*h` per layer: biases on every linear layer (`3h` QKV + `h` out + `4h` FFN up + `h` FFN down = `9h`) + 2 LayerNorms with γ and β each (`2 * 2h`).
    - `2*h`: the final LayerNorm before the output head.
- Assuming a fp32, memory footprint for a typical model is:
    - m_params = `4N`
    - m_grads = `4N`
    - m_optim = `(4 + 4) * N` (optim needs moment 1 and moment 2)
- Assuming a mixed precision, bf16, memory footprint for a typical model is:
    - m_params = `2N`
    - m_grads = `2N`
    - m_params_fp32 = `4N`
    - m_optim = `(4 + 4) * N` (optim needs moment 1 and moment 2)
Note on why Mixed precision: a weight update is `lr × grad`, which is tiny, something like 0.0001. So, we multiply the learning rate with the master grad copy and then cast that to bf16 to update the weights. Note that mixed precision training saves nothing over full precision training but the inference and training are 2x faster. 
- There is a complex formula for memory requirement for activation weights. Not including it here. In short, memory footprint scales linearly with batch size and scales quadratically with seq length. This means the activation memory is the part that will blow up when we increase our batch size or train with longer sequences.
- For Llama models, increasing context length with batch size = 1 blows up activation weights quadratically. For large numbers of input tokens (i.e., large batch sizes/sequences), activations become by far the largest memory burden. ![alt text](image.png)
- Activation Recomputation: Say, we have `Y = X * W` and we need to compute gradient to update `W`. We could either store `X` or we could recompute `X`. In Transformers, paper figured that discarding MHA internals and recomputing it saves 70% memory with only 2.7% extra compute cost with everything else (FFN, layer norms etc.,) intact in the memory!! This is called "selective approach".
- Gradient checkpointing: Save activations (`X`s) at the start of the block and drop everything else inside the blocks from memory. When the backward pass reaches layer 11, rerun the forward pass for that one block from its saved input, get X, compute the gradients, and free that memory. Then move on to layer 10. Below figure describes it the best. 'Checkpoint' in the sense, we recompute from the nearest checkpoint.. in this case, the start of block 11 is the nearest checkpoint. ![alt text](image-1.png)
- HFU >= MFU. MFU is the bareminimum computation needed to execute forward + backward pass successfully. HFU is MFU + computation needed to recompute the attention matrices (or any other intermediary matrices disposed). If we have small GPUs for the model we are training then expect HFU to be considerably higher than MFU. As GPUs tend to accommodate intermediary matrices, HFU will tend to -> MFU.

General theme from here on: 
- We improve GPU utilization if we overlap the CPU usage with HBM wait time.
- Aim to have Tensor core used more than CUDA core i.e., bucket the matrices to max out per GPU Tensor core utilization before calling collective.  

### Data Parallelism
In DP, each GPU gets its own copy of model. A node contains 8 GPUs. Inter-node communication is pretty fast. They are connected with interconnects. Generally, each GPU runs a micro-batch. 1 batch can be of size 16. A micro-batch can be of size 2 and a batch could be spread across a node. This enables faster training of the batch.
Approach:
- Naive DP: Do a forward. Then do a full backward. Full backward populates the gradients. Then send the gradients across to other GPUs like in the below Gantt chart. This operation is called allreduce. It sends its copy and gathers the copies from other instances and averages it based on the world size. Then runs and optimizer and loop goes on. This is clearly inefficient. Why wait for backward of all the layers to be completed? 
![alt text](image-3.png)
- Overlap gradient sync with backward pass: After we are done with computing the layer 2's gradients and while we are yet to complete the computation of layer 1 and 0's gradient, we work on allreduce for layer 2. We get the weights from all the GPUs in the node. Once we get the last set of weights the GPU will update the gradients. Also, the hooks are triggered immediately. These hooks are per parameter and they don't wait for the layer's computation to complete.   
![alt text](<Screenshot 2026-11-28 at 2.39.13 AM.png>)
- Bucketing: It is often inefficient to hook the reduce to each parameter (kinda streaming the gradients). This is because we want to use the tensor core for huge matmuls to maximize the efficiency. Therefore we wait until the gradients to be scattered are bucketed, and once filled, we dispatch them to leverage the tensor core.
![alt text](image-4.png)
- Using Gradient Accumulation: Imagine a batch of 16 and a minibatch of 2. If we ran the above bucket logic on a node of 4 GPUs, we'd basically be keeping the interconnect lines busy after each forward/backward pass.. btw, in this case you'd need 8 GPUs to retain `gbs=16`. Instead, we could gradient accumulate 2 passes for each GPU (i.e., 2 microbatches) and then trigger an allreduce at the start of 2nd pass. This essentially means, `bs = gbs = mbs * grad_acc_steps * dp`. `dp` is the total number of instances with copy.

Given a targeted global batch size, we can thus trade gradient accumulation steps for data-parallel processes to speed up training.

In practice, we tend to maximize the data-parallel size (number of instances) over gradient accumulation as much as possible since data parallelism is inherently parallel, unlike the sequential nature of gradient accumulation. Gradient accumulation is then added on top of data parallelism to achieve the target global batch size, when scaling data parallelism alone is not sufficient before you run out of GPUs.

#### Example
Let's say we want to train a recent model with a gbs of 4M tokens and a sequence length of 4k. Our batch size will thus be 1,024 samples (we pick the closest power of 2). Let's assume we observe that a single GPU can only fit mbs=2 in memory, and we have 128 GPUs available for training. This means with 4 gradient accumulation steps, we'll achieve our goal of 1,024 samples or 4M tokens per training step. Now, what if we suddenly have 512 GPUs available? We can achieve the same gbs by keeping mbs=2 and setting the number of gradient accumulation steps to 1, which will result in faster training!

### Intuition behind Allreduce/Allgather mechanism
Intuition behind why Allreduce uses a ring mechanism with 2*(N-1) hops. Imagine below case to start with:
- GPU 0 starts with: [10, 20, 30]
- GPU 1 starts with: [ 1,  2,  3]
- GPU 2 starts with: [ 4,  5,  6]

#### How it works
- Each worker splits its data tensor into N equal chunks (assuming there are N GPUs) and communicates only with its left and right neighbors, running two sequential phases of N - 1 steps.
- Phase 1 (Scatter-Gather i.e., Share-Reduce): Lasts N-1 hops (2 in this case).
    - Hop 1:
        - GPU 0 sends 10 → GPU 1, which immediately adds 1 + 10 = 11
        - GPU 1 sends 2 → GPU 2, which immediately adds 5 + 2 = 7
        - GPU 2 sends 6 → GPU 0, which immediately adds 30 + 6 = 36
    - Hop 2:
        - GPU 1 sends 11 → GPU 2, which immediately adds 4 + 11 = 15 (Chunk 0 done!)
        - GPU 2 sends 7 → GPU 0, which immediately adds 20 + 7 = 27 (Chunk 1 done!)
        - GPU 0 sends 36 → GPU 1, which immediately adds 3 + 36 = 39 (Chunk 2 done!)
- Phase 2 (All-Gather i.e., Share only): Lasts N-1 hops (2 in this case). Each GPU sends its S/N sized completed chunk to the GPU on its right.
    - In N-1 hops, all GPUs will have all the shards.

Note: Why not just broadcast in phase 2? Broadcasting S/N sized chunk from 1 GPU to all the GPUs at once will choke the switches. Mind you, all the other GPUs would also be trying to simultaneously broadcast at the same time. There is an optimal algorithm though that uses Tree/doubling algorithm (refer Rabenseifner's algorithm for more details). 

#### Latency 
Now that we understand the mechanism, below is the graph of throughput scaling with DP. Why is the throughput falling as we scale?
![alt text](image-2.png)

Key facts to recollect:
- A Node generally contains 8 GPUs.
- Intra-node comms is pretty fast.
- Inter-node comms is relatively slow.
- Scaling to, say, 512 GPUs means lot of the DP instances are sitting outside a Node. This means some of the hops are going to be Inter-node which will which drive up the latency.
- Also, if we are gonna use 512 GPUs, we'd need 1022 hops i.e., latency grows linearly with increasing instance count. 

Therefore, pure DP computes pretty fast and spends much of its time waiting for gradient sync due to network latency. This leads to a throughput drop at scale.

#### Downsides of pure DP
As you can see, DP needs the full model params loaded into the memory. 
- A 70B param model would need 140GB just to load the params let alone inferencing/training. That's way more than 1 H100 can handle.
- We can also see the DP's throughput drop upon scaling. 


### Collectives
- Allgather: gather all shards before operation
- Allreduce sum: sum all the tensors before the operation
- Allreduce avg: avg all the tensors before the operation
- ReduceScatter:??

All 3 use the ring mechanism.

### Training
- Main pretraining (90%+ of tokens), train at 4k–8k sequence length. End of pretraining (context extension also called mid-training) ramps sequence length up (e.g., 8k → 32k → 128k) with long-document data on the last few percent of pretraining tokens, then carry that capability into post-training.


Questions:
- What is this mixed precision? bp16?
