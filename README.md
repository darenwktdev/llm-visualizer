# Interactive 3D Distributed LLM Training & Architecture Visualizer

A high-fidelity, interactive browser-based visualization tool to explore LLM architectures, calculate layer parameters, and simulate 3D distributed training strategies (Data, Tensor, and Pipeline Parallelism).

🚀 **Live Demo:** [https://darenwktdev.github.io/llm-visualizer/](https://darenwktdev.github.io/llm-visualizer/)

---

## Key Features

### 1. 3D Parallelism Configurator & Map
*   **Parallelism Tuning**: Tweak range sliders to set **Data Parallel (DP)**, **Tensor Parallel (TP)**, and **Pipeline Parallel (PP)** split parameters.
*   **GPU Grid Visualization**: Automatically maps GPU ranks, rendering DP replica columns and PP stage boxes enclosing layer shards.
*   **TP Shard Division**: Individual linear layers (embeddings, QKV projections, MLP projections) are visually split into TP segments colored by group index.
*   **Interactive Shard Inspector**: Hover over any GPU segment to inspect its rank coordinates, local token microbatch item ranges, local weight matrix shape (e.g.vocab dimensions), and sharded memory footprint.

### 2. Accelerator Advisor (OOM Checks)
*   **Multi-Hardware Support**: Select from standard hardware cards:
    *   **NVIDIA GPUs**: H100 SXM (80GB), A100 SXM (80GB), A100 PCIe (40GB), H200 SXM (141GB), B200 (192GB), L4 (24GB), T4 (16GB)
    *   **Google TPUs**: TPU v4 (32GB), TPU v5p (95GB), TPU v5e (16GB)
*   **Memory Utilization Check**: Dynamically calculates weight params memory, local batch activations memory, and sharded KV Cache memory per GPU.
*   **Fits / Tight / OOM Badging**: Appends color-coded status badges:
    *   💚 **Fits**: Comfortable memory footprint ($\le 75\%$ load).
    *   💛 **Tight**: Near capacity ($75\% - 100\%$ load), high risk of peak OOM during backward pass.
    *   ❤️ **OOM**: Exceeds accelerator memory limit ($>100\%$ load).

### 3. Single-Device Model Inspector
*   **Architectures Supported**: Toggle between **GPT-2 (Small)** and **LLaMA 3 (8B)**.
*   **Token-by-Token Visualizer**: Inspect raw input, tokenization mappings, token IDs, learned positional embeddings, attention score heatmaps (Q, K, V matrix multiplies, causal masking, softmax, and top-k/top-p sampling filters), and output projections.
*   **Interactive Layer Details**: Click on any architectural block to view its corresponding PyTorch execution code, shapes, and equations.

---

## Local Development

Since this visualizer is a static single-page application (SPA), it runs instantly in any browser. A simple Node.js development server is provided to serve files locally.

### Prerequisites
*   [Node.js](https://nodejs.org/) (v16+)

### Setup
1.  Clone the repository:
    ```bash
    git clone https://github.com/darenwktdev/llm-visualizer.git
    cd llm-visualizer
    ```
2.  Install dependencies & start the server:
    ```bash
    npm install
    npm start
    ```
3.  Open [http://localhost:8080/](http://localhost:8080/) in your browser.

---

## URL Navigation
The visualizer uses URL hash routing to enable direct page loads and back/forward browser navigation:
*   [#/model-architecture](https://darenwktdev.github.io/llm-visualizer/#/model-architecture): Explorer for single-device layers and token math.
*   [#/distributed-training](https://darenwktdev.github.io/llm-visualizer/#/distributed-training): Visualizer for distributed training splits and accelerator compatibility.

---

## License
MIT License. Feel free to use and extend!
