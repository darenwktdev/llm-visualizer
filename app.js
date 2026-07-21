// Model State
let state = {
  model: 'gpt2',
  B: 2,
  T: 5,
  V: 50257,
  C: 768,
  h: 12,
  N: 12,
  tieEmbeddings: true,
  displayMode: 'values' // 'values' or 'symbols'
};

// Distributed Training State
const ACCELERATORS = {
  'nvidia-h100-80': { name: 'NVIDIA H100 SXM', memBytes: 80 * 1e9, type: 'GPU' },
  'nvidia-a100-80': { name: 'NVIDIA A100 SXM', memBytes: 80 * 1e9, type: 'GPU' },
  'nvidia-a100-40': { name: 'NVIDIA A100 PCIe', memBytes: 40 * 1e9, type: 'GPU' },
  'nvidia-h200-141': { name: 'NVIDIA H200 SXM', memBytes: 141 * 1e9, type: 'GPU' },
  'nvidia-b200-192': { name: 'NVIDIA B200', memBytes: 192 * 1e9, type: 'GPU' },
  'nvidia-l4-24': { name: 'NVIDIA L4', memBytes: 24 * 1e9, type: 'GPU' },
  'nvidia-t4-16': { name: 'NVIDIA T4', memBytes: 16 * 1e9, type: 'GPU' },
  'google-tpu-v4-32': { name: 'Google TPU v4', memBytes: 32 * 1e9, type: 'TPU' },
  'google-tpu-v5p-95': { name: 'Google TPU v5p', memBytes: 95 * 1e9, type: 'TPU' },
  'google-tpu-v5e-16': { name: 'Google TPU v5e', memBytes: 16 * 1e9, type: 'TPU' }
};

const CONTEXT_LENGTH_VALUES = [
  1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576
];

const CONTEXT_LENGTH_LABELS = [
  '1,024 (1k)', '2,048 (2k)', '4,096 (4k)', '8,192 (8k)', '16,384 (16k)',
  '32,768 (32k)', '65,536 (64k)', '131,072 (128k)', '262,144 (256k)',
  '524,288 (512k)', '1,048,576 (1M)'
];

let distState = {
  activeTab: 'architecture',
  gpus: 8,
  tp: 2,
  pp: 2,
  dp: 2,
  T: 1024,
  selectedAccelerator: 'nvidia-a100-80',
  selectedGpu: 0,
  isSimulating: false,
  simInterval: null,
  simTimelineIndex: -1
};

// Hover Inspector Timeout and helpers
let hideTimeout = null;

const demoSentences = [
  { raw: "AI is a powerful tool", tokens: ["AI", "is", "a", "powerful", "tool"], ids: [9552, 318, 257, 3665, 1787] },
  { raw: "Llama is cute animal", tokens: ["Llama", "is", "cute", "animal"], ids: [3429, 318, 12836, 4429] },
  { raw: "Learning math is fun", tokens: ["Learning", "math", "is", "fun"], ids: [14339, 9364, 318, 1257] },
  { raw: "Data science is cool", tokens: ["Data", "science", "is", "cool"], ids: [10214, 5328, 318, 3815] },
  { raw: "Open source is great", tokens: ["Open", "source", "is", "great"], ids: [16853, 4015, 318, 1049] },
  { raw: "Coding makes me happy", tokens: ["Coding", "makes", "me", "happy"], ids: [38294, 1838, 502, 3072] },
  { raw: "Web apps run fast", tokens: ["Web", "apps", "run", "fast"], ids: [12863, 7365, 1205, 3049] },
  { raw: "Keep it super simple", tokens: ["Keep", "it", "super", "simple"], ids: [14125, 340, 2636, 2829] },
  { raw: "Always try your best", tokens: ["Always", "try", "your", "best"], ids: [15253, 1381, 534, 1266] },
  { raw: "Good morning to you", tokens: ["Good", "morning", "to", "you"], ids: [10289, 4443, 284, 345] },
  { raw: "Nice to meet you", tokens: ["Nice", "to", "meet", "you"], ids: [19438, 284, 2341, 345] },
  { raw: "Let it go now", tokens: ["Let", "it", "go", "now"], ids: [1424, 340, 467, 823] },
  { raw: "Time waits for none", tokens: ["Time", "waits", "for", "none"], ids: [12523, 21829, 329, 5815] },
  { raw: "Stay humble stay focus", tokens: ["Stay", "humble", "stay", "focus"], ids: [22105, 19283, 7421, 2381] },
  { raw: "Success needs hard work", tokens: ["Success", "needs", "hard", "work"], ids: [20423, 2931, 2058, 670] },
  { raw: "Robot must obey order", tokens: ["Robot", "must", "obey", "order"], ids: [12043, 1416, 26978, 1504] }
];

// Layer Definitions for Inspector
const gpt2Metadata = {
  raw_input: {
    name: "Raw String Batch (Input)",
    badge: "TEXT INPUT",
    formula: "\\text{Batch} = [\\text{prompt}_1, \\text{prompt}_2, \\dots, \\text{prompt}_B]",
    formulaText: "Batch = [Prompt_1, Prompt_2, ..., Prompt_B]",
    desc: "The raw human-readable text input representing a batch of B sentences to be processed in parallel. <div class=\"desc-example-section\"><span class=\"desc-example-label\">Example</span>Here we have a batch size of B = 2 prompts: \"Fox jump over\" and \"Robot loves code.\"</div>",
    intuition: "The raw human-readable prompt or text that you want the model to process.",
    code: `# Raw input prompts (strings)
prompts = [
    "AI is a double edged",
    "Robot loves code."
]`,
    calcSym: "0",
    calcFn: (s) => 0
  },
  tokenizer: {
    name: "GPT-2 BPE Tokenizer",
    badge: "TOKENIZER",
    formula: "\\text{Tokens} = \\text{BPE}(\\text{Text})",
    formulaText: "Tokens = BPE(Text)  (looks up vocab & pads sequence)",
    desc: "Splits raw string sentences into subword tokens, looks up their corresponding integer IDs in the vocabulary table, and appends padding tokens (<pad>) to the shorter sequences to align them to a fixed sequence context length (T) for parallel batch processing.",
    intuition: "Translates human words into standardized dictionary index numbers (tokens). It's like looking up words in a giant catalog to get their numeric IDs.",
    code: `# Load the tokenizer
import tiktoken
tokenizer = tiktoken.get_encoding("gpt2")`,
    calcSym: "0",
    calcFn: (s) => 0
  },
  tokenized_strings: {
    name: "Tokenized Word Subsegments",
    badge: "TOKENS ARRAY",
    formula: "\\text{Tokens} = [t_1, t_2, \\dots, t_T]",
    formulaText: "Tokens = [Token_1, Token_2, ..., Token_T] (padded if sequence < T)",
    desc: "The text input split into subword token segments. Shorter sequences in the batch are padded with special padding tokens (&lt;pad&gt;) to align them to the uniform context length T. <div class=\"desc-example-section\"><span class=\"desc-example-label\">Example</span>For sequence length T = 5, the prompt \"Fox jump over\" is padded to: <code>['Fox', 'jump', 'over', '&lt;pad&gt;', '&lt;pad&gt;']</code>.</div>",
    intuition: "Human text split into its basic semantic segments, showing padding tokens if needed to align sequence lengths.",
    code: `# Decode token IDs back to string segments (for visualization)
tokenized_words = [
    [tokenizer.decode([t]) for t in ids]
    for ids in token_ids
]`,
    calcSym: "0",
    calcFn: (s) => 0
  },
  token_ids: {
    name: "Token IDs (Vector IDs)",
    badge: "TENSOR",
    formula: "x \\in \\mathbb{Z}^{B \\times T}",
    formulaText: "x = matrix of vocab indices of shape (B, T)",
    desc: "Maps each string token to its unique vocabulary index integer. This results in an integer matrix of shape (B, T) which is passed to the embedding layers. <div class=\"desc-example-section\"><span class=\"desc-example-label\">Example</span>The tokenized words are mapped to numeric vocab IDs such as: <code>[1040, 2038, 492, 50256, 50256]</code>.</div>",
    intuition: "The actual numeric array of indices representing the words. This format is ready for mathematical processing.",
    code: `# Convert text strings to lists of token ID integers
token_ids = [tokenizer.encode(p) for p in prompts]

# Pad/truncate sequences to alignment length T (e.g., T=5)
token_ids = [
    ids[:T] + [50256] * max(0, T - len(ids))
    for ids in token_ids
]
input_tensor = torch.tensor(token_ids) # Shape: (B, T)`,
    calcSym: "0",
    calcFn: (s) => 0
  },
  token_embed: {
    name: "Token Embedding Table",
    badge: "EMBEDDING",
    formula: "y = \\text{one\\_hot}(x) \\cdot W_e",
    formulaText: "y = one_hot(x) * W_e  (lookup embeddings)",
    desc: "Maps input discrete token IDs (from a vocabulary of size V) into dense continuous vector representations of dimension C.",
    intuition: "Maps discrete word numbers to high-dimensional concept coordinates. It gives words their initial 'meaning vector.'",
    code: `# Word token embedding table
# Vocabulary size V=50257, Embedding dimension C=768
self.tok_emb = nn.Embedding(vocab_size, emb_dim)

# Lookup dense concept coordinates
tok_embeds = self.tok_emb(in_idx) # (B, T) -> (B, T, C)`,
    inShapeSym: "(B, T)",
    outShapeSym: "(B, T, C)",
    calcSym: "V \\times C",
    calcFn: (s) => s.V * s.C
  },
  position_embed: {
    name: "Learned Position Embedding",
    badge: "EMBEDDING",
    formula: "y = W_p",
    formulaText: "y = W_p  (learned sequence position weights)",
    desc: "Adds learned position vectors to input tokens to give the model absolute position information (since self-attention has no native concept of sequence order). The maximum context window is fixed to 1024 in standard GPT-2.",
    intuition: "Gives the model a sense of sentence order (e.g., distinguishing 'dog bites man' from 'man bites dog'). Attention alone has no concept of sequence position.",
    code: `# Learned Position Embedding table
# Max context length=1024, Embedding dimension C=768
self.pos_emb = nn.Embedding(context_length, emb_dim)

# Retrieve absolute position vectors
pos_embeds = self.pos_emb(
    torch.arange(seq_len, device=in_idx.device)
) # (T) -> (T, C)`,
    inShapeSym: "(T)",
    outShapeSym: "(T, C)",
    calcSym: "\\text{MaxSeqLen} \\times C \\quad (1024 \\times C)",
    calcFn: (s) => 1024 * s.C
  },
  layernorm_bottom: {
    name: "Layer Normalization 1",
    badge: "NORM",
    formula: "\\text{LN}(x) = \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} \\odot \\gamma + \\beta",
    formulaText: "LN(x) = (x - mean) / std * gamma + beta",
    desc: "Normalizes features across the channel dimension C. Crucial for training stability. Applies standard mean/variance normalization plus trainable scaling (gamma) and shifting (beta) parameters.",
    intuition: "Stabilizes training by standardizing feature ranges. Like normalizing audio volume levels so signals don't distort or fade away.",
    code: `class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift

# Usage inside Transformer block:
self.norm1 = LayerNorm(emb_dim)
x = self.norm1(x) # (B, T, C) -> (B, T, C)`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, C)",
    calcSym: "2 \\times C",
    calcFn: (s) => 2 * s.C
  },
  linear_c3c: {
    name: "QKV Projection (Linear)",
    badge: "LINEAR",
    formula: "y = x \\cdot W_{qkv} + b_{qkv}",
    formulaText: "y = x * W_qkv + b_qkv",
    desc: "A single linear projection that expands channels from C to 3C. The resulting tensor is split along the channel dimension to produce the Query, Key, and Value vectors for all heads.",
    intuition: "Projects the token vectors into three distinct roles for self-attention: Query (what I'm looking for), Key (what I have), and Value (what I contain).",
    code: `# QKV Projection (Projects hidden dimension C to 3C)
self.W_qkv = nn.Linear(emb_dim, 3 * emb_dim, bias=qkv_bias)

# Generate combined Query, Key, Value representations
qkv = self.W_qkv(x) # (B, T, C) -> (B, T, 3C)`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, 3 \\times C)",
    calcSym: "C \\times C \\times 3 + C \\times 3",
    calcFn: (s) => s.C * (s.C * 3) + (s.C * 3)
  },
  attn_slice: {
    name: "QKV Slicing & Reshaping",
    badge: "RESHAPE & VIEW",
    formula: "\\text{Slice \\& Reshape: } (B, T, 3C) \\to 3 \\times (B, h, T, d_k)",
    formulaText: "Reshape & Transpose: (B, T, 3C) -> Q, K, V each (B, h, T, d_k)",
    desc: "Splits the projected activation channels from 3C (2304) into 3 individual Query, Key, and Value vectors of size C (768). Then, reshapes each to 12 heads of dimension d_k = 64, and transposes sequence and head axes to (B, h, T, d_k) for parallel multi-head execution.",
    intuition: "Instead of having one massive brain try to track everything at once, we slice the channel space to create multiple parallel 'specialist heads'. For example, Head 1 might focus on subject-verb agreements, Head 2 might link pronouns back to nouns, and Head 3 might check punctuation rules.",
    code: `# Slice QKV projections into Q, K, V heads
b, num_tokens, _ = x.shape
keys = self.W_key(x).view(b, num_tokens, num_heads, head_dim)
values = self.W_value(x).view(b, num_tokens, num_heads, head_dim)
queries = self.W_query(x).view(b, num_tokens, num_heads, head_dim)

# Transpose for parallel multi-head attention: (B, h, T, d_k)
keys = keys.transpose(1, 2)
queries = queries.transpose(1, 2)
values = values.transpose(1, 2)`,
    inShapeSym: "(B, T, 3C)",
    outShapeSym: "3 \\times (B, h, T, d_k)",
    calcSym: "0",
    calcFn: (s) => 0
  },
  attn_head: {
    name: "Scale Dot-Product Attention",
    badge: "ATTENTION",
    formula: "\\text{Attention}(Q, K, V) = \\text{Softmax}\\left(\\frac{Q K^T}{\\sqrt{d_k}}\\right) V",
    formulaText: "Attention(Q, K, V) = Softmax(Q * K^T / sqrt(d_k)) * V",
    desc: "Computes interactions between tokens across h heads. Each head runs in parallel with a projected dimension d_k = C/h. Q matches with K to create weights, which scale V.",
    intuition: "Each head performs independent matching in parallel. One head connects a verb to its subject, another connects adjectives to their nouns, and another links a pronoun (like 'she') back to the name it refers to (like 'Alice').",
    code: `# Compute Scaled Dot-Product Attention in parallel
context_vec = torch.nn.functional.scaled_dot_product_attention(
    queries, keys, values,
    attn_mask=None,
    dropout_p=self.dropout_p if self.training else 0.0,
    is_causal=True # Automatically applies causal masking
)`,
    inShapeSym: "Q, K, V: (B, T, C/h)",
    outShapeSym: "(B, T, C/h) \\quad \\text{per head}",
    calcSym: "0 \\quad \\text{(No parameters inside core attention)}",
    calcFn: (s) => 0
  },
  concat: {
    name: "Head Concatenation",
    badge: "CONCAT",
    formula: "y = [\\text{head}_1; \\text{head}_2; \\dots; \\text{head}_h]",
    formulaText: "y = Concatenate(head_1, head_2, ..., head_h)",
    desc: "Collects the outputs of all h attention heads (each shape B x T x C/h) and concatenates them along the channel dimension back into a single C-dimensional vector.",
    intuition: "Gathers the findings from all of our specialist attention heads (the grammar tracker, the pronoun linker, the adjective finder, etc.) and bundles their individual insights back into a single unified vector.",
    code: `# Concatenate heads along channel dimension C
# (B, h, T, d_k) -> (B, T, h * d_k) where h * d_k = C
context_vec = context_vec.transpose(1, 2).reshape(b, num_tokens, d_out)`,
    inShapeSym: "h \\times (B, T, C/h)",
    outShapeSym: "(B, T, C)",
    calcSym: "0",
    calcFn: (s) => 0
  },
  linear_cc: {
    name: "Attention Output Projection (Linear)",
    badge: "LINEAR",
    formula: "y = x \\cdot W_o + b_o",
    formulaText: "y = x * W_o + b_o",
    desc: "Projects the concatenated attention outputs back into the hidden space C. This allows interaction and mixing of information across the different heads.",
    intuition: "Mixes the findings of all parallel attention heads together and restores the vector back into the unified channel space.",
    code: `# Project concatenated heads back to hid_dim
self.out_proj = nn.Linear(d_out, d_out)
context_vec = self.out_proj(context_vec) # (B, T, C) -> (B, T, C)`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, C)",
    calcSym: "C \\times C + C",
    calcFn: (s) => s.C * s.C + s.C
  },
  layernorm_mid: {
    name: "Layer Normalization 2",
    badge: "NORM",
    formula: "\\text{LN}(x) = \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} \\odot \\gamma + \\beta",
    formulaText: "LN(x) = (x - mean) / std * gamma + beta",
    desc: "The second LayerNorm in the block. Normalizes the output of the attention mechanism (after adding the residual connection) before passing it to the Feed Forward MLP.",
    intuition: "Stabilizes training by standardizing feature ranges. Like normalizing audio volume levels so signals don't distort or fade away.",
    code: `class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift

# Usage inside Transformer block:
self.norm2 = LayerNorm(emb_dim)
x = self.norm2(x) # (B, T, C) -> (B, T, C)`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, C)",
    calcSym: "2 \\times C",
    calcFn: (s) => 2 * s.C
  },
  feed_forward: {
    name: "Feed Forward Network (MLP)",
    badge: "MLP / FFN",
    formula: "\\text{FFN}(x) = \\text{GELU}(x \\cdot W_1 + b_1) \\cdot W_2 + b_2",
    formulaText: "FFN(x) = GELU(x * W_1 + b_1) * W_2 + b_2",
    desc: "A position-wise network consisting of two linear mappings: an expansion layer from C to 4C, a GELU activation function, and a contraction layer back from 4C to C.",
    intuition: "The model's 'factual memory / reasoning' stage. Processes each token independently to look up rules, associate concepts, and synthesize new information.",
    code: `# Feed-Forward MLP block (Expansion C -> 4C -> C)
self.layers = nn.Sequential(
    nn.Linear(emb_dim, 4 * emb_dim),
    GELU(),
    nn.Linear(4 * emb_dim, emb_dim),
)
x = self.layers(x) # (B, T, C) -> (B, T, C)`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, C)",
    calcSym: "\\text{Layer LN} + (C \\times 4C + 4C) + (4C \\times C + C)",
    calcFn: (s) => (s.C * (4 * s.C) + 4 * s.C) + ((4 * s.C) * s.C + s.C)
  },
  layernorm_top: {
    name: "Final Layer Normalization",
    badge: "NORM",
    formula: "\\text{LN}(x) = \\frac{x - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} \\odot \\gamma + \\beta",
    formulaText: "LN(x) = (x - mean) / std * gamma + beta",
    desc: "A final normalization layer applied to the outputs of the N-th Transformer layer before they are projected back to vocabulary logits.",
    intuition: "Stabilizes training by standardizing feature ranges. Like normalizing audio volume levels so signals don't distort or fade away.",
    code: `class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift

# Usage in GPTModel:
self.final_norm = LayerNorm(emb_dim)
x = self.final_norm(x) # (B, T, C) -> (B, T, C)`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, C)",
    calcSym: "2 \\times C",
    calcFn: (s) => 2 * s.C
  },
  linear_cv: {
    name: "Output Projection (Linear)",
    badge: "LINEAR",
    formula: "y = x \\cdot W_{out} + b_{out}",
    formulaText: "y = x * W_out + b_out",
    desc: "Projects the model's final representations of size C to vocabulary scores (logits) of size V. GPT-2 ties/shares this weight matrix with the Token Embedding table to reduce model size.",
    intuition: "Translates the final abstract concepts back into vocabulary word scores (logits) to predict which word comes next.",
    code: `# Final logits vocabulary projection (C -> Vocab Size V)
self.out_head = nn.Linear(emb_dim, vocab_size, bias=True)

# Generate vocabulary logits for prediction
logits = self.out_head(x) # (B, T, C) -> (B, T, V)`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, V)",
    calcSym: "C \\times V + V \\quad (\\text{Weights shared if tied})",
    calcFn: (s) => s.tieEmbeddings ? s.V : (s.C * s.V + s.V)
  },
  softmax: {
    name: "Logits Softmax",
    badge: "SOFTMAX",
    formula: "P(x_i) = \\frac{e^{x_i}}{\\sum_j e^{x_j}}",
    formulaText: "P(x_i) = exp(x_i) / sum(exp(x_j))",
    desc: "Converts raw logit scores of vocab size V to probability values that sum to 1. Used to sample the next token in sequence generation.",
    intuition: "Translates raw logits into probability percentages. Converts raw numbers to confidence levels between 0% and 100% that sum up to 1.0 for next token prediction.",
    code: `# Apply Softmax to convert raw logits to probabilities
probabilities = torch.softmax(logits, dim=-1) # Shape: (B, T, V)`,
    inShapeSym: "(B, T, V)",
    outShapeSym: "(B, T, V)",
    calcSym: "0",
    calcFn: (s) => 0
  },
  // Scale Dot-Product breakout details
  attn_matmul_bottom: {
    name: "Attention Matrix multiplication (QK^T)",
    badge: "MATMUL",
    formula: "A = Q \\cdot K^T",
    formulaText: "A = Q * K^T  (similarity score matrix)",
    desc: "Performs matrix multiplication between Query (Q) and transposed Key (K) tensors to calculate raw attention weights representing token similarity scores.",
    intuition: "Computes raw relationship scores between words. Multiplies Query (what I'm looking for) by Key (what others have) to get a raw correlation matrix.",
    code: `# Compute pairwise similarity scores between tokens (Q * K^T)
# Q: (B, h, T, d_k), K^T: (B, h, d_k, T)
scores = torch.matmul(queries, keys.transpose(-2, -1)) # Shape: (B, h, T, T)`,
    inShapeSym: "Q: (B, T, d_k), \\quad K: (B, T, d_k)",
    outShapeSym: "(B, T, T)",
    calcSym: "0",
    calcFn: (s) => 0
  },
  attn_scale: {
    name: "Attention Scaling",
    badge: "SCALE",
    formula: "A_{scaled} = \\frac{A}{\\sqrt{d_k}}",
    formulaText: "A_scaled = A / sqrt(d_k)",
    desc: "Divides scores by the square root of the head dimension d_k = C/h. Prevents dot-products from growing extremely large in high dimensions, which would cause Softmax gradients to vanish.",
    intuition: "Reduces score values to keep them stable. Prevents attention weights from getting too extreme, which would cause learning to freeze.",
    code: `# Scale similarity scores to prevent exploding values
# head_dim = d_k
scores = scores / math.sqrt(head_dim) # Shape: (B, h, T, T)`,
    inShapeSym: "(B, T, T)",
    outShapeSym: "(B, T, T)",
    calcSym: "0",
    calcFn: (s) => 0
  },
  attn_mask: {
    name: "Causal Attention Masking",
    badge: "MASK",
    formula: "M_{ij} = \\begin{cases} 0 & i \\ge j \\\\ -\\infty & i < j \\end{cases}",
    formulaText: "Mask(A_scaled)  (forces autoregressive causal constraint)",
    desc: "Blocks the model from looking at future tokens during autoregressive training. A triangular mask sets attention values for future tokens to negative infinity, making Softmax weights 0.",
    intuition: "The 'causal constraint' rules. Blinds the model from looking at words that come after the current position so it only predicts by looking back, never forward.",
    code: `# Apply causal attention mask to hide future tokens
mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
scores.masked_fill_(mask, float('-inf')) # Shape: (B, h, T, T)`,
    inShapeSym: "(B, T, T)",
    outShapeSym: "(B, T, T)",
    calcSym: "0",
    calcFn: (s) => 0
  },
  attn_softmax: {
    name: "Attention Softmax",
    badge: "SOFTMAX",
    formula: "\\text{Softmax}(A_{ij}) = \\frac{e^{A_{ij}}}{\\sum_k e^{A_{ik}}}",
    formulaText: "Weights = Softmax(A)  (softmax over token row scores)",
    desc: "Applies Softmax function over rows to normalize attention weights into positive probabilities summing to 1.",
    intuition: "Normalizes attention weights. Converts raw scores into percentage focus (probabilities) that add up to 1.0, so the model knows where to distribute its focus.",
    code: `# Normalize masked attention scores into probabilities
attention_weights = torch.softmax(scores, dim=-1) # Shape: (B, h, T, T)`,
    inShapeSym: "(B, T, T)",
    outShapeSym: "(B, T, T)",
    calcSym: "0",
    calcFn: (s) => 0
  },
  attn_matmul_top: {
    name: "Attention Matrix multiplication (A * V)",
    badge: "MATMUL",
    formula: "\\text{Out} = A \\cdot V",
    formulaText: "Out = A * V  (weighted aggregate value tokens)",
    desc: "Multiplies the Softmax attention probabilities with the Value tensor (V) to get the final head representation. Tokens aggregate values of other tokens based on their attention alignment.",
    intuition: "Mixes the words based on attention scores. Takes the percentage focus weights and aggregates the corresponding Values (actual semantic meanings) from other words.",
    code: `# Aggregate token values using normalized attention weights
# attention_weights: (B, h, T, T), values: (B, h, T, d_k)
out = torch.matmul(attention_weights, values) # Shape: (B, h, T, d_k)`,
    inShapeSym: "A: (B, T, T), \\quad V: (B, T, d_k)",
    outShapeSym: "(B, T, d_k)",
    calcSym: "0",
    calcFn: (s) => 0
  },
  residual: {
    name: "Residual Connection (Skip Connection)",
    badge: "SKIP CONNECTION",
    formula: "y = x + \\text{Sublayer}(x)",
    formulaText: "Output = Input + Sublayer(Input)",
    desc: "Provides a 'highway' for the original input signal to flow directly through the block without modification. This prevents vanishing gradients during training and helps the model retain lower-level context details.",
    intuition: "Provides a 'highway' for the original input signal to flow directly through the block without modification. This prevents vanishing gradients during training and helps the model retain lower-level context details.",
    code: `# Residual addition to facilitate deep gradient flow
shortcut = x
x = shortcut + sublayer_output`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, C)",
    calcSym: "0",
    calcFn: (s) => 0
  }
};

const llamaMetadata = {
  raw_input: {
    name: "Raw String Batch (Input)",
    badge: "TEXT INPUT",
    formula: "\\text{Batch} = [\\text{prompt}_1, \\text{prompt}_2, \\dots, \\text{prompt}_B]",
    formulaText: "Batch = [Prompt_1, Prompt_2, ..., Prompt_B]",
    desc: "The raw human-readable text input representing a batch of B sentences to be processed in parallel. <div class=\"desc-example-section\"><span class=\"desc-example-label\">Example</span>Here we have a batch size of B = 2 prompts: \"Llama is cute\" and \"AI is powerful\"</div>",
    intuition: "The raw human-readable prompt or text that you want the model to process.",
    code: `# Raw input prompts (strings)
prompts = [
    "Llama is cute",
    "AI is powerful"
]`,
    calcSym: "0",
    calcFn: (s) => 0
  },
  tokenizer: {
    name: "Tiktoken BPE Tokenizer",
    badge: "TOKENIZER",
    formula: "\\text{Tokens} = \\text{Tiktoken}(\\text{Text})",
    formulaText: "Tokens = Tiktoken(Text) (uses vocab size V=128256)",
    desc: "Splits raw string sentences into subword tokens based on the Tiktoken vocabulary of size V = 128256 used by LLaMA 3.",
    intuition: "Splits strings into standardized subword segments. LLaMA 3 uses a much larger vocabulary size (128,256) than LLaMA 2 (32,000) or GPT-2 (50,257) for better multilingual representation.",
    code: `from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")`,
    calcSym: "0",
    calcFn: (s) => 0
  },
  tokenized_strings: {
    name: "Tokenized Word Subsegments",
    badge: "TOKENS ARRAY",
    formula: "\\text{Tokens} = [t_1, t_2, \\dots, t_T]",
    formulaText: "Tokens = [Token_1, Token_2, ..., Token_T] (padded if sequence < T)",
    desc: "The text input split into LLaMA's subword token segments, padded with 0/unk to uniform context length T. <div class=\"desc-example-section\"><span class=\"desc-example-label\">Example</span>For T=5, \"Llama is cute\" splits to: <code>['Llama', 'is', 'cute', '&lt;pad&gt;', '&lt;pad&gt;']</code></div>",
    intuition: "Words split into dictionary chunks ready to be processed.",
    code: `# Tokenize input prompts to strings list
tokenized_words = [tokenizer.tokenize(p) for p in prompts]`,
    calcSym: "0",
    calcFn: (s) => 0
  },
  token_ids: {
    name: "Token IDs (Vector IDs)",
    badge: "TENSOR",
    formula: "x \\in \\mathbb{Z}^{B \\times T}",
    formulaText: "x = matrix of vocab indices of shape (B, T)",
    desc: "Maps tokens to their unique vocabulary index integer. LLaMA 3 maps tokens to indices between 0 and 128255. <div class=\"desc-example-section\"><span class=\"desc-example-label\">Example</span>Mapped numerical token IDs: <code>[3429, 318, 12836, 0, 0]</code>.</div>",
    intuition: "Integers representing tokens, ready for the embedding matrix lookup.",
    code: `input_ids = tokenizer(prompts, return_tensors="pt", padding=True).input_ids`,
    calcSym: "0",
    calcFn: (s) => 0
  },
  token_embed: {
    name: "Word Embedding Table",
    badge: "EMBEDDING",
    formula: "y = \\text{Lookup}(x) \\cdot W_e",
    formulaText: "y = Lookup(x, W_e)  (maps token ID to embedding coordinate)",
    desc: "Maps discrete token IDs to dense vectors of dimension C = 4096. Note: LLaMA 3 does NOT add positional embeddings at this stage.",
    intuition: "Looks up word concept coordinates in a 4096-dimensional space. Unlike GPT-2, positional information is added later inside attention using Rotary Embeddings (RoPE).",
    code: `# Word token embedding table (C = 4096)
self.embed_tokens = nn.Embedding(vocab_size, dim)

# Lookup dense embeddings
x = self.embed_tokens(input_ids) # (B, T) -> (B, T, C)`,
    inShapeSym: "(B, T)",
    outShapeSym: "(B, T, C)",
    calcSym: "V \\times C",
    calcFn: (s) => s.V * s.C
  },
  rmsnorm_bottom: {
    name: "RMS Normalization 1",
    badge: "NORM",
    formula: "\\text{RMSNorm}(x) = \\frac{x}{\\sqrt{\\frac{1}{C}\\sum_{i=1}^C x_i^2 + \\epsilon}} \\odot \\gamma",
    formulaText: "RMSNorm(x) = (x / RMS(x)) * weight",
    desc: "Root Mean Square Normalization. Scales the activation vectors by their root mean square instead of subtracting the mean. This is mathematically simpler and faster than LayerNorm while offering identical training benefits.",
    intuition: "Normalizes the length of activation vectors without shifting their center. Saves computations and keeps signal sizes stable.",
    code: `class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight

# Usage in transformer block:
x = self.attention_norm(x)`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, C)",
    calcSym: "C",
    calcFn: (s) => s.C
  },
  linear_qkv_gqa: {
    name: "QKV Projection (GQA)",
    badge: "LINEAR",
    formula: "Q = x \\cdot W_q, \\quad K = x \\cdot W_k, \\quad V = x \\cdot W_v",
    formulaText: "Q = x * W_q, K = x * W_k, V = x * W_v",
    desc: "Projects embeddings to Query, Key, and Value vectors. LLaMA 3 uses Grouped-Query Attention (GQA) with 32 Query heads but only 8 Key and Value heads. Query heads are divided into 8 groups of 4; all Query heads in a group share a single Key and Value head to reduce memory bandwidth bottleneck.",
    intuition: "Calculates the Q, K, and V coordinates. By using only 8 Key/Value heads for 32 Query heads, the model loads 4x less key-value data during text generation, accelerating inference.",
    code: `# Key, Query, Value projections (GQA style)
self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)

xq = self.q_proj(x) # (B, T, C) -> (B, T, h_q * d_k)
xk = self.k_proj(x) # (B, T, C) -> (B, T, h_kv * d_k)
xv = self.v_proj(x) # (B, T, C) -> (B, T, h_kv * d_k)`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, (h_q + 2 \\times h_{kv}) \\times d_k)",
    calcSym: "C \\times C \\times (1 + 2 \\times \\frac{h_{kv}}{h_q})",
    calcFn: (s) => s.C * (s.C + 2 * (s.C / 4))
  },
  attn_slice_rope: {
    name: "Slicing & Rotary Position Embedding (RoPE)",
    badge: "ROPE / VIEW",
    formula: "\\text{RoPE}(x_i) = \\begin{pmatrix} \\cos(i\\theta) & -\\sin(i\\theta) \\\\ \\sin(i\\theta) & \\cos(i\\theta) \\end{pmatrix} \\begin{pmatrix} x_{i,2k} \\\\ x_{i,2k+1} \\end{pmatrix}",
    formulaText: "q_rope = RoPE(q, position), k_rope = RoPE(k, position)",
    desc: "Slices Q, K, V activations into heads and applies Rotary Position Embeddings (RoPE) to Query and Key activations. RoPE rotates pairs of values in 2D coordinate spaces based on token index and dimension frequency, capturing relative distances between words natively.",
    intuition: "Instead of adding coordinates at the input layer, it rotates individual query/key coordinate pairs in a circle. The amount of rotation depends on word position, encoding relative sequence order mathematically.",
    code: `def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    # Reshape and treat as complex numbers for rotation
    xq_ = torch.view_as_complex(xq.reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    
    # Perform complex multiplication (rotation)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)

# Apply to query and keys inside attention forward:
xq, xk = apply_rotary_emb(xq, xk, freqs_cis=freqs_cis)`,
    inShapeSym: "3 \\times (B, T, h, d_k)",
    outShapeSym: "3 \\times (B, h, T, d_k)",
    calcSym: "0",
    calcFn: (s) => 0
  },
  attn_head_gqa: {
    name: "Grouped-Query Attention (GQA)",
    badge: "ATTENTION",
    formula: "\\text{GQA}(Q, K, V) = \\text{Softmax}\\left(\\frac{Q K^T}{\\sqrt{d_k}}\\right) V",
    formulaText: "Attention(Q_head, K_shared, V_shared) per head group",
    desc: "Computes interaction scores between tokens. For Grouped-Query Attention, Key & Value heads are replicated (repeated 4 times) so they align with Query heads before computing scaled dot-product attention in parallel.",
    intuition: "Queries search key repositories. 4 Query heads share 1 KV group, reducing KV cache storage sizes in GPU memory by 4x during generation.",
    code: `# Replicate KV heads to match queries heads count (GQA expansion)
keys = torch.repeat_interleave(keys, dim=1, repeats=4) # (B, h_kv, T, d_k) -> (B, h_q, T, d_k)
values = torch.repeat_interleave(values, dim=1, repeats=4) # (B, h_kv, T, d_k) -> (B, h_q, T, d_k)

# Compute standard attention on expanded heads
output = torch.nn.functional.scaled_dot_product_attention(
    queries, keys, values, is_causal=True
)`,
    inShapeSym: "Q: (B, h_q, T, d_k), \\ K, V: (B, h_{kv}, T, d_k)",
    outShapeSym: "(B, h_q, T, d_k)",
    calcSym: "0",
    calcFn: (s) => 0
  },
  concat: {
    name: "Head Concatenation",
    badge: "CONCAT",
    formula: "y = [\\text{head}_1; \\text{head}_2; \\dots; \\text{head}_{h_q}]",
    formulaText: "y = Concatenate(head_1, head_2, ..., head_hq)",
    desc: "Collects the outputs of all 32 Query attention heads (each shape B x T x 128) and concatenates them along the channel dimension back into a single C-dimensional vector (C = 4096).",
    intuition: "Gathers findings from all 32 attention head groups and packs them back into a single vector.",
    code: `# Reshape and concatenate parallel attention head outputs
output = output.transpose(1, 2).reshape(b, seq_len, dim) # (B, h_q, T, d_k) -> (B, T, C)`,
    inShapeSym: "h_q \\times (B, T, d_k)",
    outShapeSym: "(B, T, C)",
    calcSym: "0",
    calcFn: (s) => 0
  },
  linear_cc: {
    name: "Attention Output Projection",
    badge: "LINEAR",
    formula: "y = x \\cdot W_o",
    formulaText: "y = x * W_o",
    desc: "Projects concatenated attention results back to hidden dimension C=4096. Restores vector to mixing space.",
    intuition: "Integrates information from all heads and projects it back to hidden space.",
    code: `# Project merged heads back to model space C
self.wo = nn.Linear(n_heads * head_dim, dim, bias=False)
output = self.wo(output) # (B, T, C) -> (B, T, C)`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, C)",
    calcSym: "C \\times C",
    calcFn: (s) => s.C * s.C
  },
  rmsnorm_mid: {
    name: "RMS Normalization 2",
    badge: "NORM",
    formula: "\\text{RMSNorm}(x) = \\frac{x}{\\sqrt{\\frac{1}{C}\\sum_{i=1}^C x_i^2 + \\epsilon}} \\odot \\gamma",
    formulaText: "RMSNorm(x) = (x / RMS(x)) * weight",
    desc: "The second RMSNorm in the LLaMA block. Normalizes the output of attention (plus skip connection) before FFN.",
    intuition: "Normalizes the signal size prior to FFN computation, ensuring numerical stability.",
    code: `# RMSNorm 2 usage (Pre-MLP/FFN)
x = self.ffn_norm(x) # (B, T, C) -> (B, T, C)`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, C)",
    calcSym: "C",
    calcFn: (s) => s.C
  },
  mlp_swiglu: {
    name: "SwiGLU MLP Block",
    badge: "MLP / FFN",
    formula: "\\text{SwiGLU}(x) = \\left( \\text{SiLU}(x \\cdot W_{\\text{gate}}) \\odot (x \\cdot W_{\\text{up}}) \\right) \\cdot W_{\\text{down}}",
    formulaText: "FFN = (SiLU(x * W_gate) * (x * W_up)) * W_down",
    desc: "Feed-Forward network using a SwiGLU structure. It projects hidden states to a larger hidden dimension (e.g. 11008) via Gate and Up layers, applies SiLU (Swish) activation, multiplies them element-wise, and projects back to C using Down weights.",
    intuition: "Reasoning unit. Instead of standard feed-forward networks, LLaMA uses SwiGLU (Gate * Up) to filter features, showing superior performance on factual storage.",
    code: `class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        # Gate weight w1, Down w2, Up w3
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        # SwiGLU: SiLU(w1(x)) * w3(x) projected by w2
        return self.w2(F.silu(self.w1(x)) * self.w3(x))`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, C)",
    calcSym: "2 \\times C \\times H_{\\text{mlp}} + H_{\\text{mlp}} \\times C",
    calcFn: (s) => 3 * s.C * Math.floor(8 * s.C / 3)
  },
  rmsnorm_top: {
    name: "Final RMS Normalization",
    badge: "NORM",
    formula: "\\text{RMSNorm}(x) = \\frac{x}{\\sqrt{\\frac{1}{C}\\sum_{i=1}^C x_i^2 + \\epsilon}} \\odot \\gamma",
    formulaText: "RMSNorm(x) = (x / RMS(x)) * weight",
    desc: "A final RMSNorm layer applied to outputs of the final (32nd) block prior to predicting vocabulary logits.",
    intuition: "Standardizes feature scales before translating to vocabulary probabilities.",
    code: `# Final RMSNorm normalization
self.norm = RMSNorm(dim, eps=norm_eps)
x = self.norm(x) # (B, T, C) -> (B, T, C)`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, C)",
    calcSym: "C",
    calcFn: (s) => s.C
  },
  linear_cv: {
    name: "Output Projection (LM Head)",
    badge: "LINEAR",
    formula: "y = x \\cdot W_{\\text{lm\\_head}}",
    formulaText: "y = x * W_lm_head",
    desc: "Projects final vectors to vocabulary size V=32000. These weights are untied (separate from input embedding weights).",
    intuition: "Translates abstract features into vocabulary logits. Unlike GPT-2, LLaMA uses a completely separate weight matrix from input embeddings.",
    code: `# LM Head Vocabulary Projection
self.output = nn.Linear(dim, vocab_size, bias=False)
logits = self.output(x) # (B, T, C) -> (B, T, V)`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, V)",
    calcSym: "C \\times V",
    calcFn: (s) => s.C * s.V
  },
  softmax: {
    name: "Logits Softmax",
    badge: "SOFTMAX",
    formula: "P(x_i) = \\frac{e^{x_i}}{\\sum_j e^{x_j}}",
    formulaText: "P(x_i) = exp(x_i) / sum(exp(x_j))",
    desc: "Applies Softmax over vocabulary logits to output next word probability scores summing to 1.",
    intuition: "Normalizes predictions into percentage confidence scores summing to 100%.",
    code: `# Softmax to get probability distribution
probabilities = torch.softmax(logits, dim=-1) # Shape: (B, T, V)`,
    inShapeSym: "(B, T, V)",
    outShapeSym: "(B, T, V)",
    calcSym: "0",
    calcFn: (s) => 0
  },
  residual: {
    name: "Residual Connection",
    badge: "SKIP CONNECTION",
    formula: "y = x + \\text{Sublayer}(x)",
    formulaText: "Output = Input + Sublayer(Input)",
    desc: "Provides highway connection to flow inputs directly through blocks, assisting gradient backpropagation.",
    intuition: "Addition pathway allowing signals to flow deep without vanishing.",
    code: `# Residual bypass
x = x + attention_output
x = x + mlp_output`,
    inShapeSym: "(B, T, C)",
    outShapeSym: "(B, T, C)",
    calcSym: "0",
    calcFn: (s) => 0
  }
};

let layerMetadata = gpt2Metadata;

// Formatter Helpers
function formatNumber(num) {
  if (num >= 1e9) {
    return (num / 1e9).toFixed(1) + 'B';
  }
  if (num >= 1e6) {
    return (num / 1e6).toFixed(1) + 'M';
  }
  if (num >= 1e3) {
    return (num / 1e3).toFixed(1) + 'K';
  }
  return num.toString();
}

function formatPrecise(num) {
  return Math.round(num).toLocaleString('en-US');
}

function formatBytes(bytes) {
  if (bytes >= 1e9) {
    return (bytes / 1e9).toFixed(1) + ' GB';
  }
  if (bytes >= 1e6) {
    return (bytes / 1e6).toFixed(1) + ' MB';
  }
  if (bytes >= 1e3) {
    return (bytes / 1e3).toFixed(1) + ' KB';
  }
  return bytes + ' B';
}

function getPrecisionBreakdownHtml(count) {
  return `
    <div class="breakdown-row">
      <span>Float32 (4B)</span>
      <span>${formatBytes(count * 4)}</span>
    </div>
    <div class="breakdown-row">
      <span>Float16 / BF16 (2B)</span>
      <span>${formatBytes(count * 2)}</span>
    </div>
    <div class="breakdown-row">
      <span>Int8 / FP8 (1B)</span>
      <span>${formatBytes(count * 1)}</span>
    </div>
    <div class="breakdown-row">
      <span>Int4 (0.5B / 4-bit)</span>
      <span>${formatBytes(count * 0.5)}</span>
    </div>
  `;
}

function commaSeparate(num) {
  return num.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

// Calculate shapes dynamically
function getShapes(s) {
  const d_k = Math.floor(s.C / s.h);
  return {
    bt: `(${s.B}, ${s.T})`,
    btc: `(${s.B}, ${s.T}, ${s.C})`,
    bt_c3: `(${s.B}, ${s.T}, ${s.C * 3})`,
    bt_ch: `(${s.B}, ${s.T}, ${d_k})`,
    btt: `(${s.B}, ${s.T}, ${s.T})`,
    tc: `(${s.T}, ${s.C})`,
    btv: `(${s.B}, ${s.T}, ${s.V})`
  };
}

function getSymbolicShapes() {
  return {
    bt: "(B, T)",
    btc: "(B, T, C)",
    bt_c3: "(B, T, C*3)",
    bt_ch: "(B, T, C/h)",
    btt: "(B, T, T)",
    tc: "(T, C)",
    btv: "(B, T, V)"
  };
}

function updateInputBlocksText() {
  const B = state.B;
  const T = state.T;
  
  // Select active elements to update depending on active model
  const isLlama = state.model === 'llama3';
  
  const rawId = isLlama ? 'node-llama-raw-input' : 'node-raw-input';
  const tokensId = isLlama ? 'node-llama-tokenized-strings' : 'node-tokenized-strings';
  const idsId = isLlama ? 'node-llama-token-ids' : 'node-token-ids';
  
  const rawEl = document.getElementById(rawId);
  const tokensEl = document.getElementById(tokensId);
  const idsEl = document.getElementById(idsId);
  
  if (!rawEl || !tokensEl || !idsEl) return;
  
  // 1. Raw Strings Input
  let rawStrList = [];
  for (let i = 0; i < Math.min(B, 3); i++) {
    rawStrList.push(`"${demoSentences[i].raw}"`);
  }
  if (B > 3) {
    rawStrList.push(`(+${B - 3} more)`);
  }
  const rawTextNode = rawEl.querySelector('text:not([font-size="10"])');
  if (rawTextNode) {
    rawTextNode.textContent = `[${rawStrList.join(', ')}]`;
  }
  
  // 2. Tokens Array
  let tokensList = [];
  for (let i = 0; i < Math.min(B, 2); i++) {
    const rawTokens = demoSentences[i].tokens;
    let seqTokens = [];
    for (let t = 0; t < T; t++) {
      if (t < rawTokens.length) {
        seqTokens.push(rawTokens[t]);
      } else {
        seqTokens.push("<pad>");
      }
    }
    tokensList.push(seqTokens);
  }
  
  const tokensTextNode = tokensEl.querySelector('text:not([font-size="10"])');
  if (tokensTextNode) {
    tokensTextNode.textContent = '';
    const openOuter = document.createTextNode("[");
    tokensTextNode.appendChild(openOuter);
    
    tokensList.forEach((seq, idx) => {
      const openInner = document.createTextNode("[");
      tokensTextNode.appendChild(openInner);
      
      seq.forEach((tok, tokIdx) => {
        if (tok === "<pad>") {
          const tspan = document.createElementNS("http://www.w3.org/2000/svg", "tspan");
          tspan.setAttribute("fill", "#64748b");
          tspan.textContent = "<pad>";
          tokensTextNode.appendChild(tspan);
        } else {
          tokensTextNode.appendChild(document.createTextNode(`"${tok}"`));
        }
        
        if (tokIdx < seq.length - 1) {
          tokensTextNode.appendChild(document.createTextNode(", "));
        }
      });
      
      tokensTextNode.appendChild(document.createTextNode("]"));
      if (idx < tokensList.length - 1) {
        tokensTextNode.appendChild(document.createTextNode(", "));
      }
    });
    
    if (B > 2) {
      tokensTextNode.appendChild(document.createTextNode(", ..."));
    }
    tokensTextNode.appendChild(document.createTextNode("]"));
  }
  
  // 3. Token IDs Shape Block
  let idsList = [];
  const padVal = isLlama ? 0 : 50256;
  for (let i = 0; i < Math.min(B, 2); i++) {
    const rawIds = demoSentences[i].ids;
    let seqIds = [];
    for (let t = 0; t < T; t++) {
      if (t < rawIds.length) {
        seqIds.push(rawIds[t]);
      } else {
        seqIds.push(padVal);
      }
    }
    idsList.push(seqIds);
  }
  
  const idsTextNode = idsEl.querySelector('text:not([font-size="10"]):not([font-size="8"])');
  if (idsTextNode) {
    idsTextNode.textContent = '';
    const openOuter = document.createTextNode("[");
    idsTextNode.appendChild(openOuter);
    
    idsList.forEach((seq, idx) => {
      const openInner = document.createTextNode("[");
      idsTextNode.appendChild(openInner);
      
      seq.forEach((id, idIdx) => {
        if (id === padVal) {
          const tspan = document.createElementNS("http://www.w3.org/2000/svg", "tspan");
          tspan.setAttribute("fill", "#64748b");
          tspan.textContent = id;
          idsTextNode.appendChild(tspan);
        } else {
          idsTextNode.appendChild(document.createTextNode(id));
        }
        
        if (idIdx < seq.length - 1) {
          idsTextNode.appendChild(document.createTextNode(", "));
        }
      });
      
      idsTextNode.appendChild(document.createTextNode("]"));
      if (idx < idsList.length - 1) {
        idsTextNode.appendChild(document.createTextNode(", "));
      }
    });
    
    if (B > 2) {
      idsTextNode.appendChild(document.createTextNode(", ..."));
    }
    idsTextNode.appendChild(document.createTextNode("]"));
  }
  
  const shapeTextNode = idsEl.querySelector('text[font-size="10"]');
  if (shapeTextNode) {
    shapeTextNode.textContent = `(${B}, ${T}) Shape`;
  }
}

// Validation & Updates
function updateModelCalculations() {
  const bVal = parseInt(document.getElementById('param-b').value);
  const tVal = parseInt(document.getElementById('param-t').value);
  const vVal = parseInt(document.getElementById('param-v').value);
  const cVal = parseInt(document.getElementById('param-c').value);
  const hVal = parseInt(document.getElementById('param-h').value);
  const nVal = parseInt(document.getElementById('param-n').value);
  const tieEmbed = document.getElementById('param-sharing').checked;

  state.model = document.getElementById('model-select').value;
  state.B = bVal;
  state.T = tVal;
  state.V = vVal;
  state.C = cVal;
  state.h = hVal;
  state.N = nVal;
  state.tieEmbeddings = tieEmbed;

  // Validate divisibility of C by h
  const warningEl = document.getElementById('head-warning');
  if (cVal % hVal !== 0) {
    warningEl.classList.add('active');
  } else {
    warningEl.classList.remove('active');
  }

  // Update UI values
  document.getElementById('val-b').innerText = bVal;
  document.getElementById('val-t').innerText = tVal;
  document.getElementById('val-v').innerText = vVal;
  document.getElementById('val-c').innerText = cVal;
  document.getElementById('val-h').innerText = hVal;
  document.getElementById('val-n').innerText = nVal;

  // Sync distributed inputs and displays if elements exist
  const distBEl = document.getElementById('param-dist-b');
  
  if (distBEl) {
    distBEl.value = bVal;
    document.getElementById('val-dist-b').innerText = bVal;
  }

  // Calculate Parameter Counts
  let embedParams, attnParams, mlpParams, layerNormParams, finalLNParams, outputProjParams;

  if (state.model === 'gpt2') {
    embedParams = (vVal * cVal) + (1024 * cVal); // Vocab + Learned Position embeddings (fixed max 1024)
    
    // Single Layer calculations:
    attnParams = (cVal * (cVal * 3) + (cVal * 3)) + // QKV projection weight + bias
                 (cVal * cVal + cVal);             // Output projection weight + bias
    
    mlpParams = (cVal * (4 * cVal) + (4 * cVal)) +  // Expansion weight + bias
                ((4 * cVal) * cVal + cVal);         // Contraction weight + bias
    
    layerNormParams = (2 * cVal) + (2 * cVal);     // 2 LayerNorms per block (gamma/beta each)
    
    finalLNParams = 2 * cVal;
    
    // Output Projection cv:
    outputProjParams = tieEmbed ? 0 : (cVal * vVal + vVal); // shared weight (0 parameters) vs independent projection
  } else if (state.model === 'llama3') {
    embedParams = (vVal * cVal); // Only Word Embeddings (untied, no positional embeddings in base table)
    
    // Single Layer calculations:
    attnParams = (cVal * cVal) + (cVal * (cVal / 4)) + (cVal * (cVal / 4)) + // Q, K, V projection weights (no bias)
                 (cVal * cVal);                                            // Output projection weight (no bias)
    
    const hiddenDim = Math.floor(8 * cVal / 3);
    mlpParams = (cVal * hiddenDim * 2) + // Gate & Up projection weights (w1, w3)
                (hiddenDim * cVal);     // Down projection weight (w2)
    
    layerNormParams = cVal + cVal; // 2 RMSNorms per block (gamma weight only)
    
    finalLNParams = cVal; // Final RMSNorm
    
    outputProjParams = cVal * vVal; // LM Head Projection weight (untied, no bias)
  }
  
  const blockParams = attnParams + mlpParams + layerNormParams;
  const totalBlocksParams = nVal * blockParams;
  const totalParams = embedParams + totalBlocksParams + finalLNParams + outputProjParams;

  // Update Statistics UI
  document.getElementById('stat-total-params').innerText = formatNumber(totalParams);
  document.getElementById('stat-embed-params').innerText = formatNumber(embedParams);
  document.getElementById('stat-attn-params').innerText = formatNumber(attnParams * nVal);
  document.getElementById('stat-mlp-params').innerText = formatNumber(mlpParams * nVal);

  // Update Inline Breakdown inside the Card
  let breakdownHtml = '';
  if (state.model === 'gpt2') {
    breakdownHtml = `
      <div class="breakdown-row" style="font-weight: 600; color: #fff; margin-top: 0.2rem;">
        <span>Embeddings Layer</span>
        <span>${formatPrecise(embedParams)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 0.5rem;">
        <span>└ Token (V × C)</span>
        <span>${formatPrecise(vVal * cVal)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 0.5rem;">
        <span>└ Position (1024 × C)</span>
        <span>${formatPrecise(1024 * cVal)}</span>
      </div>
      
      <div class="breakdown-row" style="font-weight: 600; color: #fff; margin-top: 0.4rem;">
        <span>Transformer Blocks (×${nVal})</span>
        <span>${formatPrecise(totalBlocksParams)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 0.5rem; color: #a1a1aa;">
        <span>└ Block Total (per layer)</span>
        <span>${formatPrecise(blockParams)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 1rem;">
        <span>└ Attention QKV Proj</span>
        <span>${formatPrecise(cVal * cVal * 3 + cVal * 3)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 1rem;">
        <span>└ Attention Out Proj</span>
        <span>${formatPrecise(cVal * cVal + cVal)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 1rem;">
        <span>└ MLP Expansion (fc)</span>
        <span>${formatPrecise(cVal * cVal * 4 + cVal * 4)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 1rem;">
        <span>└ MLP Contraction (proj)</span>
        <span>${formatPrecise(cVal * 4 * cVal + cVal)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 1rem;">
        <span>└ LayerNorms (2 × 2 × C)</span>
        <span>${formatPrecise(layerNormParams)}</span>
      </div>
      
      <div class="breakdown-row" style="font-weight: 600; color: #fff; margin-top: 0.4rem;">
        <span>Final LayerNorm</span>
        <span>${formatPrecise(finalLNParams)}</span>
      </div>
      
      <div class="breakdown-row" style="font-weight: 600; color: #fff; margin-top: 0.4rem;">
        <span>Output Projection</span>
        <span>${formatPrecise(outputProjParams)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 0.5rem; font-style: italic; color: #94a3b8; font-size: 0.65rem;">
        <span>└ ${tieEmbed ? 'Tied to Token Embeddings' : 'Independent Projection'}</span>
      </div>
      
      <div class="breakdown-row" style="border-top: 1px dashed rgba(255,255,255,0.2); margin-top: 0.4rem; padding-top: 0.4rem; font-weight: bold; color: var(--accent-color);">
        <span>Grand Total Precise</span>
        <span>${formatPrecise(totalParams)}</span>
      </div>
    `;
  } else if (state.model === 'llama3') {
    const hiddenDim = Math.floor(8 * cVal / 3);
    breakdownHtml = `
      <div class="breakdown-row" style="font-weight: 600; color: #fff; margin-top: 0.2rem;">
        <span>Embeddings Layer</span>
        <span>${formatPrecise(embedParams)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 0.5rem;">
        <span>└ Word Embed (V × C)</span>
        <span>${formatPrecise(vVal * cVal)}</span>
      </div>
      
      <div class="breakdown-row" style="font-weight: 600; color: #fff; margin-top: 0.4rem;">
        <span>Transformer Blocks (×${nVal})</span>
        <span>${formatPrecise(totalBlocksParams)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 0.5rem; color: #a1a1aa;">
        <span>└ Block Total (per layer)</span>
        <span>${formatPrecise(blockParams)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 1rem;">
        <span>└ GQA Attention Proj</span>
        <span>${formatPrecise((cVal * cVal) + (cVal * (cVal / 4)) + (cVal * (cVal / 4)))}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 1rem;">
        <span>└ Attention Out Proj</span>
        <span>${formatPrecise(cVal * cVal)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 1rem;">
        <span>└ SwiGLU MLP Gate & Up</span>
        <span>${formatPrecise(cVal * hiddenDim * 2)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 1rem;">
        <span>└ SwiGLU MLP Down</span>
        <span>${formatPrecise(hiddenDim * cVal)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 1rem;">
        <span>└ RMSNorms (2 × C)</span>
        <span>${formatPrecise(layerNormParams)}</span>
      </div>
      
      <div class="breakdown-row" style="font-weight: 600; color: #fff; margin-top: 0.4rem;">
        <span>Final RMSNorm</span>
        <span>${formatPrecise(finalLNParams)}</span>
      </div>
      
      <div class="breakdown-row" style="font-weight: 600; color: #fff; margin-top: 0.4rem;">
        <span>LM Head Output Projection</span>
        <span>${formatPrecise(outputProjParams)}</span>
      </div>
      <div class="breakdown-row" style="padding-left: 0.5rem; font-style: italic; color: #94a3b8; font-size: 0.65rem;">
        <span>└ Independent (Untied Embeddings)</span>
      </div>
      
      <div class="breakdown-row" style="border-top: 1px dashed rgba(255,255,255,0.2); margin-top: 0.4rem; padding-top: 0.4rem; font-weight: bold; color: var(--accent-color);">
        <span>Grand Total Precise</span>
        <span>${formatPrecise(totalParams)}</span>
      </div>
    `;
  }
  document.getElementById('breakdown-total-params').innerHTML = breakdownHtml;

  // Activation memory estimation (Float32 = 4 bytes per float)
  // Let's compute elements saved per transformer block:
  // LN1 input: B * T * C
  // QKV projections: B * T * 3C
  // Attention matrix: B * h * T * T (scores)
  // Attention output: B * T * C
  // Attention projection output: B * T * C
  // LN2 input: B * T * C
  // MLP intermediate: B * T * 4C
  // Plus embedding activations: B * T * C
  // Plus logits size: B * T * V
  const blockActElements = (bVal * tVal * cVal) + // LN1
                            (bVal * tVal * cVal * 3) + // QKV
                            (bVal * hVal * tVal * tVal) + // Attn matrix
                            (bVal * tVal * cVal) + // Attn out
                            (bVal * tVal * cVal) + // Attn proj
                            (bVal * tVal * cVal) + // LN2
                            (bVal * tVal * cVal * 4); // MLP inter
  
  const totalActElements = (bVal * tVal * cVal) + // Embed Output
                            (nVal * blockActElements) + 
                            (bVal * tVal * cVal) + // Final LN out
                            (bVal * tVal * vVal); // Logits

  const actMemoryBytes = totalActElements * 4;
  document.getElementById('stat-act-mem').innerText = formatBytes(actMemoryBytes);

  // Update breakdowns
  const embedBreakdownHtml = `
    <div class="breakdown-row">
      <span>Token (V × C)</span>
      <span>${formatPrecise(vVal * cVal)}</span>
    </div>
    <div class="breakdown-row">
      <span>Position (1024 × C)</span>
      <span>${formatPrecise(1024 * cVal)}</span>
    </div>
  `;
  document.getElementById('breakdown-embed-params').innerHTML = embedBreakdownHtml;

  const attnBreakdownHtml = `
    <div class="breakdown-row">
      <span>QKV Proj (×${nVal})</span>
      <span>${formatPrecise(nVal * (cVal * cVal * 3 + cVal * 3))}</span>
    </div>
    <div class="breakdown-row" style="padding-left: 0.5rem; font-size: 0.62rem; opacity: 0.7;">
      <span>└ Per Layer</span>
      <span>${formatPrecise(cVal * cVal * 3 + cVal * 3)}</span>
    </div>
    <div class="breakdown-row">
      <span>Output Proj (×${nVal})</span>
      <span>${formatPrecise(nVal * (cVal * cVal + cVal))}</span>
    </div>
    <div class="breakdown-row" style="padding-left: 0.5rem; font-size: 0.62rem; opacity: 0.7;">
      <span>└ Per Layer</span>
      <span>${formatPrecise(cVal * cVal + cVal)}</span>
    </div>
  `;
  document.getElementById('breakdown-attn-params').innerHTML = attnBreakdownHtml;

  const mlpBreakdownHtml = `
    <div class="breakdown-row">
      <span>Expansion (×${nVal})</span>
      <span>${formatPrecise(nVal * (cVal * cVal * 4 + cVal * 4))}</span>
    </div>
    <div class="breakdown-row" style="padding-left: 0.5rem; font-size: 0.62rem; opacity: 0.7;">
      <span>└ Per Layer</span>
      <span>${formatPrecise(cVal * cVal * 4 + cVal * 4)}</span>
    </div>
    <div class="breakdown-row">
      <span>Contraction (×${nVal})</span>
      <span>${formatPrecise(nVal * (cVal * 4 * cVal + cVal))}</span>
    </div>
    <div class="breakdown-row" style="padding-left: 0.5rem; font-size: 0.62rem; opacity: 0.7;">
      <span>└ Per Layer</span>
      <span>${formatPrecise(cVal * 4 * cVal + cVal)}</span>
    </div>
  `;
  document.getElementById('breakdown-mlp-params').innerHTML = mlpBreakdownHtml;

  document.getElementById('breakdown-act-mem').innerHTML = getPrecisionBreakdownHtml(totalActElements);

  // Update shapes in diagram
  updateShapesInDiagram();
  updateInputBlocksText();

  // If a node is active in the inspector, refresh its detailed values
  const activeNode = document.querySelector('.interactive-node.active');
  if (activeNode) {
    const nodeKey = activeNode.getAttribute('data-node');
    showNodeDetails(nodeKey);
  }

  // Update distributed statistics if tab is active
  if (typeof updateDistributedView === 'function' && distState.activeTab === 'distributed') {
    updateDistributedView();
  }
}

function updateShapesInDiagram() {
  const isSymbols = state.displayMode === 'symbols';
  const shapes = isSymbols ? getSymbolicShapes() : getShapes(state);

  // SVG shape text mappings
  const shapeElements = document.querySelectorAll('.shape-txt');
  shapeElements.forEach(el => {
    const shapeType = el.getAttribute('data-shape');
    if (shapes[shapeType]) {
      el.textContent = shapes[shapeType];
    }
  });

  // SVG weight dimension text mapping (displays dynamic parameter counts or formulas)
  const weightElements = document.querySelectorAll('.weight-txt');
  weightElements.forEach(el => {
    const weightType = el.getAttribute('data-weight');
    if (isSymbols) {
      let formula = '';
      if (weightType === 'v_c') {
        formula = 'V × C';
      } else if (weightType === 'max_t_c') {
        formula = '1024 × C';
      } else if (weightType === 'c') {
        formula = '2 × C';
      } else if (weightType === 'c_3c') {
        formula = '3C² + 3C';
      } else if (weightType === 'c_c') {
        formula = 'C² + C';
      } else if (weightType === 'c_4c') {
        formula = '8C² + 5C';
      } else if (weightType === 'c_v') {
        formula = state.tieEmbeddings ? 'V (tied)' : 'C × V + V';
      } else if (weightType === 'rmsnorm') {
        formula = 'C';
      } else if (weightType === 'llama_qkv') {
        formula = '1.5C²';
      } else if (weightType === 'llama_out') {
        formula = 'C²';
      } else if (weightType === 'llama_mlp') {
        formula = '3 × C × H';
      } else if (weightType === 'llama_lm_head') {
        formula = 'C × V';
      }
      el.textContent = formula;
    } else {
      let count = 0;
      if (weightType === 'v_c') {
        count = state.V * state.C;
      } else if (weightType === 'max_t_c') {
        count = 1024 * state.C;
      } else if (weightType === 'c') {
        count = 2 * state.C;
      } else if (weightType === 'c_3c') {
        count = state.C * (state.C * 3) + (state.C * 3);
      } else if (weightType === 'c_c') {
        count = state.C * state.C + state.C;
      } else if (weightType === 'c_4c') {
        count = (state.C * (state.C * 4) + (state.C * 4)) + ((state.C * 4) * state.C + state.C);
      } else if (weightType === 'c_v') {
        count = state.tieEmbeddings ? state.V : (state.C * state.V + state.V);
      } else if (weightType === 'rmsnorm') {
        count = state.C;
      } else if (weightType === 'llama_qkv') {
        count = state.C * state.C + 2 * (state.C * Math.floor(state.C / 4));
      } else if (weightType === 'llama_out') {
        count = state.C * state.C;
      } else if (weightType === 'llama_mlp') {
        count = 3 * state.C * Math.floor(8 * state.C / 3);
      } else if (weightType === 'llama_lm_head') {
        count = state.C * state.V;
      }
      el.textContent = `${formatNumber(count)} params`;
    }
  });
}

// Show Node details in the inspector panel
function showNodeDetails(nodeKey) {
  const meta = layerMetadata[nodeKey];
  if (!meta) return;



  // Fill content
  document.getElementById('insp-badge').innerText = meta.badge;
  document.getElementById('insp-name').innerText = meta.name;
  document.getElementById('insp-desc').innerHTML = meta.desc;
  document.getElementById('insp-intuition').innerHTML = meta.intuition || '';

  // Fill PyTorch Code
  const codeEl = document.getElementById('insp-pytorch-code');
  const codeRow = document.getElementById('inspector-code-row');
  if (meta.code) {
    codeRow.classList.remove('hidden');
    codeEl.textContent = meta.code;
  } else {
    codeRow.classList.add('hidden');
  }

  // Math equation (rendered using KaTeX if available)
  const mathEl = document.getElementById('insp-math');
  if (window.katex) {
    try {
      katex.render(meta.formula, mathEl, {
        throwOnError: false,
        displayMode: true
      });
    } catch (err) {
      mathEl.innerHTML = `<div class="math-fallback-code">${meta.formulaText || meta.formula}</div>`;
    }
  } else {
    mathEl.innerHTML = `<div class="math-fallback-code">${meta.formulaText || meta.formula}</div>`;
  }

  // Shapes display
  const currentShapes = getShapes(state);
  const symbolicShapes = getSymbolicShapes();
  
  let shapeInText = "";
  let shapeOutText = "";

  if (nodeKey === 'raw_input') {
    shapeInText = `N/A`;
    shapeOutText = `B &rarr; ${state.B} sentences`;
  } else if (nodeKey === 'tokenizer') {
    shapeInText = `B &rarr; ${state.B} sentences`;
    shapeOutText = `B &times; T &rarr; ${state.B} &times; ${state.T} tokens`;
  } else if (nodeKey === 'tokenized_strings') {
    shapeInText = `B &times; T &rarr; ${state.B} &times; ${state.T} tokens`;
    shapeOutText = `(B, T) &rarr; (${state.B}, ${state.T})`;
  } else if (nodeKey === 'token_ids') {
    shapeInText = `(B, T) tokens &rarr; (${state.B}, ${state.T})`;
    shapeOutText = `(B, T) IDs &rarr; (${state.B}, ${state.T})`;
  } else if (nodeKey === 'token_embed') {
    shapeInText = `${symbolicShapes.bt} &rarr; ${commaSeparate(state.B)} &times; ${state.T}`;
    shapeOutText = `${symbolicShapes.btc} &rarr; ${commaSeparate(state.B)} &times; ${state.T} &times; ${state.C}`;
  } else if (nodeKey === 'position_embed') {
    shapeInText = `${symbolicShapes.tc} (Seq slice) &rarr; ${state.T} &times; ${state.C}`;
    shapeOutText = `${symbolicShapes.tc} (Seq slice) &rarr; ${state.T} &times; ${state.C}`;
  } else if (nodeKey === 'attn_head') {
    const d_k = Math.floor(state.C / state.h);
    shapeInText = `Q, K, V: ${symbolicShapes.bt_ch} &rarr; ${state.B} &times; ${state.T} &times; ${d_k}`;
    shapeOutText = `${symbolicShapes.bt_ch} &rarr; ${state.B} &times; ${state.T} &times; ${d_k}`;
  } else if (nodeKey === 'concat') {
    const d_k = Math.floor(state.C / state.h);
    shapeInText = `h &times; ${symbolicShapes.bt_ch} &rarr; ${state.h} &times; (${state.B} &times; ${state.T} &times; ${d_k})`;
    shapeOutText = `${symbolicShapes.btc} &rarr; ${state.B} &times; ${state.T} &times; ${state.C}`;
  } else if (nodeKey === 'attn_matmul_bottom' || nodeKey === 'attn_scale' || nodeKey === 'attn_mask' || nodeKey === 'attn_softmax') {
    shapeInText = `${symbolicShapes.btt} &rarr; ${state.B} &times; ${state.T} &times; ${state.T}`;
    shapeOutText = `${symbolicShapes.btt} &rarr; ${state.B} &times; ${state.T} &times; ${state.T}`;
  } else if (nodeKey === 'attn_matmul_top') {
    const d_k = Math.floor(state.C / state.h);
    shapeInText = `A: ${symbolicShapes.btt}, V: ${symbolicShapes.bt_ch}`;
    shapeOutText = `${symbolicShapes.bt_ch} &rarr; ${state.B} &times; ${state.T} &times; ${d_k}`;
  } else if (nodeKey === 'linear_c3c') {
    shapeInText = `${symbolicShapes.btc} &rarr; ${commaSeparate(state.B)} &times; ${state.T} &times; ${state.C}`;
    shapeOutText = `${symbolicShapes.bt_c3} &rarr; ${commaSeparate(state.B)} &times; ${state.T} &times; ${state.C * 3}`;
  } else if (nodeKey === 'linear_cv') {
    shapeInText = `${symbolicShapes.btc} &rarr; ${commaSeparate(state.B)} &times; ${state.T} &times; ${state.C}`;
    shapeOutText = `${symbolicShapes.btv} &rarr; ${commaSeparate(state.B)} &times; ${state.T} &times; ${state.V}`;
  } else if (nodeKey === 'softmax') {
    shapeInText = `${symbolicShapes.btv} &rarr; ${commaSeparate(state.B)} &times; ${state.T} &times; ${state.V}`;
    shapeOutText = `${symbolicShapes.btv} &rarr; ${commaSeparate(state.B)} &times; ${state.T} &times; ${state.V}`;
  } else {
    shapeInText = `${symbolicShapes.btc} &rarr; ${commaSeparate(state.B)} &times; ${state.T} &times; ${state.C}`;
    shapeOutText = `${symbolicShapes.btc} &rarr; ${commaSeparate(state.B)} &times; ${state.T} &times; ${state.C}`;
  }

  document.getElementById('insp-in-shape').innerHTML = shapeInText;
  document.getElementById('insp-out-shape').innerHTML = shapeOutText;

  // Parameter calculation display
  const isSymbols = state.displayMode === 'symbols';
  if (isSymbols) {
    const rawFormula = meta.calcSym || '0';
    document.getElementById('insp-params').innerText = rawFormula
      .replace(/\\times/g, '×')
      .replace(/\\quad/g, ' ')
      .replace(/\\text{([^}]+)}/g, '$1');
  } else {
    const totalLayerParams = meta.calcFn(state);
    document.getElementById('insp-params').innerText = commaSeparate(totalLayerParams);
  }
  
  let mathParamFormula = meta.calcSym;
  // Substitute numerical values in symbolic equations for display
  mathParamFormula = mathParamFormula
    .replace(/V/g, state.V) // 50257 (no comma)
    .replace(/C\*3/g, commaSeparate(state.C * 3))
    .replace(/C/g, commaSeparate(state.C));

  const calcEl = document.getElementById('insp-params-calc');
  if (window.katex) {
    try {
      katex.render(mathParamFormula, calcEl, { throwOnError: false });
    } catch (err) {
      calcEl.innerHTML = `<code class="math-fallback-code">${mathParamFormula.replace(/\\times/g, '×').replace(/\\quad/g, ' ').replace(/\\text{([^}]+)}/g, '$1')}</code>`;
    }
  } else {
    calcEl.innerHTML = `<code class="math-fallback-code">${mathParamFormula.replace(/\\times/g, '×').replace(/\\quad/g, ' ').replace(/\\text{([^}]+)}/g, '$1')}</code>`;
  }

  // Handle optional custom visualizations
  const visBlock = document.getElementById('inspector-visualization');
  const visContent = document.getElementById('vis-content');
  
  const customVisHtml = getCustomVisualizationHTML(nodeKey, state);
  if (customVisHtml) {
    visBlock.classList.remove('hidden');
    visContent.innerHTML = customVisHtml;
  } else {
    visBlock.classList.add('hidden');
    visContent.innerHTML = '';
  }
}

// Dynamic Popup Positioning next to block
function positionInspector(node) {
  const inspectorEl = document.querySelector('.inspector');
  const scroller = document.querySelector('.visualizer-container');
  
  const scrollerRect = scroller.getBoundingClientRect();
  const nodeRect = node.getBoundingClientRect();
  
  const leftOffset = nodeRect.left - scrollerRect.left;
  const topOffset = nodeRect.top - scrollerRect.top + scroller.scrollTop;
  
  const popupWidth = 360;
  const gap = -4; // slight overlap makes mouse gliding easier
  
  let leftPosition = 0;
  if (leftOffset < 400) {
    leftPosition = leftOffset + nodeRect.width + gap;
  } else {
    leftPosition = leftOffset - popupWidth - gap;
  }
  
  inspectorEl.style.left = `${leftPosition}px`;
  inspectorEl.style.top = `${topOffset}px`;
}

function openInspector(nodeKey, nodeEl) {
  if (hideTimeout) {
    clearTimeout(hideTimeout);
    hideTimeout = null;
  }
  
  const inspectorEl = document.querySelector('.inspector');
  showNodeDetails(nodeKey);
  positionInspector(nodeEl);
  
  inspectorEl.style.display = 'flex';
  inspectorEl.offsetHeight; // force reflow
  inspectorEl.classList.add('active-popup');
}

function closeInspectorDelayed() {
  if (hideTimeout) clearTimeout(hideTimeout);
  hideTimeout = setTimeout(() => {
    const inspectorEl = document.querySelector('.inspector');
    inspectorEl.classList.remove('active-popup');
    setTimeout(() => {
      if (!inspectorEl.classList.contains('active-popup')) {
        inspectorEl.style.display = 'none';
        clearInspectorContent();
      }
    }, 150);
    
    unhighlightShapes();
    clearFlows();
  }, 100);
}

function clearInspectorContent() {
  const visBlock = document.getElementById('inspector-visualization');
  const visContent = document.getElementById('vis-content');
  if (visBlock) visBlock.classList.add('hidden');
  if (visContent) visContent.innerHTML = '';
}

function updateInputAttributes(id, attrs) {
  const el = document.getElementById(id);
  if (el) {
    el.min = attrs.min;
    el.max = attrs.max;
    el.step = attrs.step;
    el.value = attrs.value;
  }
}

function switchModel(modelName) {
  state.model = modelName;
  
  const gpt2Diag = document.getElementById('gpt2-diagram');
  const llamaDiag = document.getElementById('llama3-diagram');
  const sharingRow = document.getElementById('param-sharing').closest('.checkbox-card');
  
  if (modelName === 'gpt2') {
    if (gpt2Diag) gpt2Diag.classList.remove('hidden');
    if (llamaDiag) llamaDiag.classList.add('hidden');
    
    updateInputAttributes('param-c', { min: 128, max: 2048, step: 64, value: 768 });
    updateInputAttributes('param-v', { min: 5000, max: 60000, step: 1, value: 50257 });
    updateInputAttributes('param-h', { min: 1, max: 32, step: 1, value: 12 });
    updateInputAttributes('param-n', { min: 1, max: 48, step: 1, value: 12 });
    
    document.getElementById('param-sharing').checked = true;
    if (sharingRow) sharingRow.style.opacity = '1.0';
    document.getElementById('param-sharing').disabled = false;
    
    layerMetadata = gpt2Metadata;
  } else if (modelName === 'llama3') {
    if (gpt2Diag) gpt2Diag.classList.add('hidden');
    if (llamaDiag) llamaDiag.classList.remove('hidden');
    
    updateInputAttributes('param-c', { min: 512, max: 8192, step: 512, value: 4096 });
    updateInputAttributes('param-v', { min: 1000, max: 150000, step: 1, value: 128256 });
    updateInputAttributes('param-h', { min: 8, max: 64, step: 8, value: 32 });
    updateInputAttributes('param-n', { min: 8, max: 80, step: 4, value: 32 });
    
    document.getElementById('param-sharing').checked = false;
    if (sharingRow) sharingRow.style.opacity = '0.5';
    document.getElementById('param-sharing').disabled = true;
    
    layerMetadata = llamaMetadata;
  }
  
  updateModelCalculations();
}

// Setup Event Listeners
function setupListeners() {
  // Sidebar toggling for responsive layout
  const sidebar = document.querySelector('.sidebar');
  const overlay = document.getElementById('sidebar-overlay');
  const toggleBtn = document.getElementById('toggle-sidebar-btn');
  const closeBtn = document.getElementById('close-sidebar-btn');

  if (toggleBtn) {
    toggleBtn.addEventListener('click', () => {
      sidebar.classList.add('open');
      overlay.classList.add('active');
    });
  }

  if (closeBtn) {
    closeBtn.addEventListener('click', () => {
      sidebar.classList.remove('open');
      overlay.classList.remove('active');
    });
  }

  if (overlay) {
    overlay.addEventListener('click', () => {
      sidebar.classList.remove('open');
      overlay.classList.remove('active');
    });
  }

  // Model Selector
  document.getElementById('model-select').addEventListener('change', (e) => {
    switchModel(e.target.value);
  });

  // Config sliders change
  const sliders = ['param-b', 'param-t', 'param-v', 'param-c', 'param-h', 'param-n'];
  sliders.forEach(id => {
    document.getElementById(id).addEventListener('input', updateModelCalculations);
  });

  // Embedding share checkbox
  document.getElementById('param-sharing').addEventListener('change', updateModelCalculations);

  // Mode buttons
  const valBtn = document.getElementById('toggle-shapes-btn');
  const symBtn = document.getElementById('toggle-shapes-symbolic-btn');

  valBtn.addEventListener('click', () => {
    valBtn.classList.add('active');
    symBtn.classList.remove('active');
    state.displayMode = 'values';
    updateShapesInDiagram();
  });

  symBtn.addEventListener('click', () => {
    symBtn.classList.add('active');
    valBtn.classList.remove('active');
    state.displayMode = 'symbols';
    updateShapesInDiagram();
  });

  // Trainable parameters toggle button
  const paramsBtn = document.getElementById('toggle-params-btn');
  paramsBtn.addEventListener('click', () => {
    paramsBtn.classList.toggle('active');
    const container = document.querySelector('.visualizer-container');
    if (paramsBtn.classList.contains('active')) {
      container.classList.remove('hide-weights');
    } else {
      container.classList.add('hide-weights');
    }
  });

  // Interactive SVG nodes
  const nodes = document.querySelectorAll('.interactive-node');
  nodes.forEach(node => {
    node.addEventListener('mouseenter', () => {
      nodes.forEach(n => n.classList.remove('active'));
      node.classList.add('active');

      const nodeKey = node.getAttribute('data-node');
      openInspector(nodeKey, node);
      
      unhighlightShapes();
      highlightMatchingShapes(nodeKey);

      clearFlows();
      highlightFlow(nodeKey);
    });

    node.addEventListener('mouseleave', () => {
      node.classList.remove('active');
      closeInspectorDelayed();
    });
  });

  // Hover events on the floating inspector popup itself to keep it open
  const inspectorEl = document.querySelector('.inspector');
  inspectorEl.addEventListener('mouseenter', () => {
    if (hideTimeout) {
      clearTimeout(hideTimeout);
      hideTimeout = null;
    }
  });

  inspectorEl.addEventListener('mouseleave', () => {
    closeInspectorDelayed();
  });

  // Column alignment highlights inside popup heatmaps (element-wise operations & matrix multiplication)
  inspectorEl.addEventListener('mouseover', (e) => {
    const cell = e.target.closest('.cell');
    if (cell) {
      let cellTooltip = document.querySelector('.cell-tooltip');
      if (!cellTooltip) {
        cellTooltip = document.createElement('div');
        cellTooltip.className = 'cell-tooltip';
        cellTooltip.style.position = 'absolute';
        cellTooltip.style.pointerEvents = 'none';
        cellTooltip.style.backgroundColor = 'rgba(15, 23, 42, 0.95)';
        cellTooltip.style.border = '1px solid rgba(148, 163, 184, 0.3)';
        cellTooltip.style.borderRadius = '4px';
        cellTooltip.style.padding = '4px 6px';
        cellTooltip.style.color = '#f1f5f9';
        cellTooltip.style.fontFamily = 'var(--font-mono), monospace';
        cellTooltip.style.fontSize = '9px';
        cellTooltip.style.zIndex = '99999';
        cellTooltip.style.boxShadow = '0 4px 10px rgba(0, 0, 0, 0.4)';
        cellTooltip.style.display = 'none';
        cellTooltip.style.whiteSpace = 'nowrap';
        document.body.appendChild(cellTooltip);
      }

      const type = cell.getAttribute('data-type');
      const row = cell.getAttribute('data-row');
      const col = cell.getAttribute('data-col');
      const val = cell.getAttribute('data-val');
      
      if (type === 'output' && row !== null && col !== null) {
        cell.classList.add('col-highlighted');
        // Highlight corresponding input row
        inspectorEl.querySelectorAll(`.cell[data-type="input"][data-row="${row}"]`).forEach(c => {
          c.classList.add('col-highlighted');
        });
        // Highlight weight column
        inspectorEl.querySelectorAll(`.cell[data-type="weight"][data-col="${col}"]`).forEach(c => {
          c.classList.add('col-highlighted');
        });
        // Highlight bias cell
        inspectorEl.querySelectorAll(`.cell[data-type="bias"][data-col="${col}"]`).forEach(c => {
          c.classList.add('col-highlighted');
        });
      } else if (type === 'ln-norm') {
        if (row !== null && col !== null) {
          cell.classList.add('col-highlighted');
          // Highlight the entire row in Input Activations
          inspectorEl.querySelectorAll(`.cell[data-type="ln-input"][data-row="${row}"]`).forEach(c => c.classList.add('col-highlighted'));
        }
      } else if (type === 'ln-output') {
        if (row !== null && col !== null) {
          cell.classList.add('col-highlighted');
          // Highlight the corresponding cell in Row Normalization
          inspectorEl.querySelectorAll(`.cell[data-type="ln-norm"][data-row="${row}"][data-col="${col}"]`).forEach(c => c.classList.add('col-highlighted'));
          // Highlight corresponding elements in Gamma and Beta
          inspectorEl.querySelectorAll(`.cell[data-type="ln-gamma"][data-col="${col}"]`).forEach(c => c.classList.add('col-highlighted'));
          inspectorEl.querySelectorAll(`.cell[data-type="ln-beta"][data-col="${col}"]`).forEach(c => c.classList.add('col-highlighted'));
        }
      } else if (type === 'matmul-scores') {
        if (row !== null && col !== null) {
          cell.classList.add('col-highlighted');
          // Highlight corresponding row of Query Q
          inspectorEl.querySelectorAll(`.cell[data-type="matmul-q"][data-row="${row}"]`).forEach(c => {
            c.classList.add('col-highlighted');
          });
          // Highlight corresponding column of Key Transposed K^T
          inspectorEl.querySelectorAll(`.cell[data-type="matmul-kt"][data-col="${col}"]`).forEach(c => {
            c.classList.add('col-highlighted');
          });
        }
      } else if (type === 'matmul-top-o') {
        if (row !== null && col !== null) {
          cell.classList.add('col-highlighted');
          // Highlight corresponding row of Softmax A
          inspectorEl.querySelectorAll(`.cell[data-type="matmul-top-a"][data-row="${row}"]`).forEach(c => {
            c.classList.add('col-highlighted');
          });
          // Highlight corresponding column of Values V
          inspectorEl.querySelectorAll(`.cell[data-type="matmul-top-v"][data-col="${col}"]`).forEach(c => {
            c.classList.add('col-highlighted');
          });
        }
      } else if (type === 'scale-raw') {
        if (row !== null && col !== null) {
          cell.classList.add('col-highlighted');
          // Highlight corresponding cell in Scaled Scores
          inspectorEl.querySelectorAll(`.cell[data-type="scale-scaled"][data-row="${row}"][data-col="${col}"]`).forEach(c => {
            c.classList.add('col-highlighted');
          });
        }
      } else if (type === 'scale-scaled') {
        if (row !== null && col !== null) {
          cell.classList.add('col-highlighted');
          // Highlight corresponding cell in Raw Scores
          inspectorEl.querySelectorAll(`.cell[data-type="scale-raw"][data-row="${row}"][data-col="${col}"]`).forEach(c => {
            c.classList.add('col-highlighted');
          });
        }
      } else if (['mask-input', 'mask-filter', 'mask-output'].includes(type)) {
        if (row !== null && col !== null) {
          cell.classList.add('col-highlighted');
          // Highlight corresponding cell in all three matrices in mask block
          inspectorEl.querySelectorAll(`.cell[data-type="mask-input"][data-row="${row}"][data-col="${col}"]`).forEach(c => c.classList.add('col-highlighted'));
          inspectorEl.querySelectorAll(`.cell[data-type="mask-filter"][data-row="${row}"][data-col="${col}"]`).forEach(c => c.classList.add('col-highlighted'));
          inspectorEl.querySelectorAll(`.cell[data-type="mask-output"][data-row="${row}"][data-col="${col}"]`).forEach(c => c.classList.add('col-highlighted'));
        }
      } else if (['softmax-input', 'softmax-output'].includes(type)) {
        if (row !== null && col !== null) {
          cell.classList.add('col-highlighted');
          // Highlight corresponding cell in both matrices in softmax block
          inspectorEl.querySelectorAll(`.cell[data-type="softmax-input"][data-row="${row}"][data-col="${col}"]`).forEach(c => c.classList.add('col-highlighted'));
          inspectorEl.querySelectorAll(`.cell[data-type="softmax-output"][data-row="${row}"][data-col="${col}"]`).forEach(c => c.classList.add('col-highlighted'));
        }
      } else if (type === 'qkv-head') {
        if (row !== null && col !== null) {
          cell.classList.add('col-highlighted');
          const head = parseInt(cell.getAttribute('data-head'));
          const segment = cell.getAttribute('data-segment');
          const cVal = parseInt(col);
          const targetCol = head * 3 + Math.floor(cVal * 3 / 8);
          // Highlight corresponding cell in 1. Concatenated QKV Tensor
          inspectorEl.querySelectorAll(`.cell[data-type="qkv-concat"][data-segment="${segment}"][data-row="${row}"][data-col="${targetCol}"]`).forEach(c => {
            c.classList.add('col-highlighted');
          });
        }
      } else if (type === 'qkv-concat') {
        if (row !== null && col !== null) {
          cell.classList.add('col-highlighted');
          const segment = cell.getAttribute('data-segment');
          const cVal = parseInt(col);
          const head = Math.floor(cVal / 3);
          const colInHead = cVal % 3;
          const subcells = [];
          if (colInHead === 0) {
            subcells.push(0, 1, 2);
          } else if (colInHead === 1) {
            subcells.push(3, 4, 5);
          } else if (colInHead === 2) {
            subcells.push(6, 7);
          }
          subcells.forEach(subcol => {
            inspectorEl.querySelectorAll(`.cell[data-type="qkv-head"][data-head="${head}"][data-segment="${segment}"][data-row="${row}"][data-col="${subcol}"]`).forEach(c => {
              c.classList.add('col-highlighted');
            });
          });
        }
      } else if (type === 'concat-head') {
        if (row !== null && col !== null) {
          cell.classList.add('col-highlighted');
          const head = parseInt(cell.getAttribute('data-head'));
          const cVal = parseInt(col);
          const targetCol = head * 6 + cVal;
          // Highlight corresponding cell in 2. Concatenated Tensor
          inspectorEl.querySelectorAll(`.cell[data-type="concat-tensor"][data-row="${row}"][data-col="${targetCol}"]`).forEach(c => {
            c.classList.add('col-highlighted');
          });
        }
      } else if (type === 'concat-tensor') {
        if (row !== null && col !== null) {
          cell.classList.add('col-highlighted');
          const cVal = parseInt(col);
          const head = Math.floor(cVal / 6);
          const colInHead = cVal % 6;
          // Highlight corresponding cell in 1. Parallel Heads
          inspectorEl.querySelectorAll(`.cell[data-type="concat-head"][data-head="${head}"][data-row="${row}"][data-col="${colInHead}"]`).forEach(c => {
            c.classList.add('col-highlighted');
          });
        }
      } else if (type === 'mlp-up-output') {
        if (row !== null && col !== null) {
          cell.classList.add('col-highlighted');
          // Highlight corresponding input row
          inspectorEl.querySelectorAll(`.cell[data-type="mlp-up-input"][data-row="${row}"]`).forEach(c => c.classList.add('col-highlighted'));
          // Highlight weight column
          inspectorEl.querySelectorAll(`.cell[data-type="mlp-up-weight"][data-col="${col}"]`).forEach(c => c.classList.add('col-highlighted'));
          // Highlight bias cell
          inspectorEl.querySelectorAll(`.cell[data-type="mlp-up-bias"][data-col="${col}"]`).forEach(c => c.classList.add('col-highlighted'));
        }
      } else if (type === 'mlp-down-output') {
        if (row !== null && col !== null) {
          cell.classList.add('col-highlighted');
          // Highlight corresponding input row
          inspectorEl.querySelectorAll(`.cell[data-type="mlp-down-input"][data-row="${row}"]`).forEach(c => c.classList.add('col-highlighted'));
          // Highlight weight column
          inspectorEl.querySelectorAll(`.cell[data-type="mlp-down-weight"][data-col="${col}"]`).forEach(c => c.classList.add('col-highlighted'));
          // Highlight bias cell
          inspectorEl.querySelectorAll(`.cell[data-type="mlp-down-bias"][data-col="${col}"]`).forEach(c => c.classList.add('col-highlighted'));
        }
      } else {
        // Highlight only the hovered cell itself (used for matmul-q, matmul-kt, matmul-top-a, matmul-top-v)
        cell.classList.add('col-highlighted');
      }

      // Show cell coordinates & values tooltip
      if (col !== null) {
        let text = '';
        if (type === 'matmul-q') {
          const rowToken = cell.getAttribute('data-row-token');
          text = `Query: "${rowToken}" (Token ${parseInt(row) + 1}) | Ch: ${parseInt(col) + 1}`;
        } else if (type === 'matmul-kt') {
          const colToken = cell.getAttribute('data-col-token');
          text = `Key: "${colToken}" (Token ${parseInt(col) + 1}) | Ch: ${parseInt(row) + 1}`;
        } else if (type === 'matmul-scores') {
          const rowToken = cell.getAttribute('data-row-token');
          const colToken = cell.getAttribute('data-col-token');
          text = `Query: "${rowToken}" &times; Key: "${colToken}"`;
        } else if (type === 'matmul-top-a') {
          const rowToken = cell.getAttribute('data-row-token');
          const colToken = cell.getAttribute('data-col-token');
          text = `Query: "${rowToken}" &times; Key: "${colToken}"`;
        } else if (type === 'matmul-top-v') {
          const rowToken = cell.getAttribute('data-row-token');
          text = `Value: "${rowToken}" (Key Token ${parseInt(row) + 1}) | Ch: ${parseInt(col) + 1}`;
        } else if (type === 'matmul-top-o') {
          const rowToken = cell.getAttribute('data-row-token');
          text = `Output: "${rowToken}" (Query Token ${parseInt(row) + 1}) | Ch: ${parseInt(col) + 1}`;
        } else if (type === 'scale-raw') {
          const rowToken = cell.getAttribute('data-row-token');
          const colToken = cell.getAttribute('data-col-token');
          text = `Raw Score: "${rowToken}" &rarr; "${colToken}"`;
        } else if (type === 'scale-scaled') {
          const rowToken = cell.getAttribute('data-row-token');
          const colToken = cell.getAttribute('data-col-token');
          text = `Scaled Score: "${rowToken}" &rarr; "${colToken}"`;
        } else if (type === 'mask-input') {
          const rowToken = cell.getAttribute('data-row-token');
          const colToken = cell.getAttribute('data-col-token');
          text = `Scaled Score: "${rowToken}" &rarr; "${colToken}"`;
        } else if (type === 'mask-filter') {
          const rowToken = cell.getAttribute('data-row-token');
          const colToken = cell.getAttribute('data-col-token');
          text = `Causal Mask: "${rowToken}" &rarr; "${colToken}"`;
        } else if (type === 'mask-output') {
          const rowToken = cell.getAttribute('data-row-token');
          const colToken = cell.getAttribute('data-col-token');
          text = `Masked Score: "${rowToken}" &rarr; "${colToken}"`;
        } else if (type === 'softmax-input') {
          const rowToken = cell.getAttribute('data-row-token');
          const colToken = cell.getAttribute('data-col-token');
          text = `Masked Score: "${rowToken}" &rarr; "${colToken}"`;
        } else if (type === 'softmax-output') {
          const rowToken = cell.getAttribute('data-row-token');
          const colToken = cell.getAttribute('data-col-token');
          text = `Attention Prob: "${rowToken}" &rarr; "${colToken}"`;
        } else if (type === 'ln-input') {
          const rowToken = cell.getAttribute('data-row-token');
          text = `Input X: "${rowToken}" (Token ${parseInt(row) + 1}) | Ch: ${parseInt(col) + 1}`;
        } else if (type === 'ln-norm') {
          const rowToken = cell.getAttribute('data-row-token');
          text = `Normalized X̂: "${rowToken}" (Token ${parseInt(row) + 1}) | Ch: ${parseInt(col) + 1}`;
        } else if (type === 'ln-gamma') {
          text = `Scale &gamma; | Ch: ${parseInt(col) + 1}`;
        } else if (type === 'ln-beta') {
          text = `Shift &beta; | Ch: ${parseInt(col) + 1}`;
        } else if (type === 'ln-output') {
          const rowToken = cell.getAttribute('data-row-token');
          text = `Output Y: "${rowToken}" (Token ${parseInt(row) + 1}) | Ch: ${parseInt(col) + 1}`;
        } else if (type === 'mlp-up-input') {
          const rowToken = cell.getAttribute('data-row-token');
          text = `Input X: "${rowToken}" (Token ${parseInt(row) + 1}) | Ch: ${parseInt(col) + 1}`;
        } else if (type === 'mlp-up-weight') {
          text = `Weight Up: in_${row} &rarr; out_${col}`;
        } else if (type === 'mlp-up-bias') {
          text = `Bias Up | Ch: ${parseInt(col) + 1}`;
        } else if (type === 'mlp-up-output') {
          const rowToken = cell.getAttribute('data-row-token');
          text = `Expanded X_up: "${rowToken}" (Token ${parseInt(row) + 1}) | Ch: ${parseInt(col) + 1}`;
        } else if (type === 'mlp-down-input') {
          const rowToken = cell.getAttribute('data-row-token');
          text = `Expanded X_up: "${rowToken}" (Token ${parseInt(row) + 1}) | Ch: ${parseInt(col) + 1}`;
        } else if (type === 'mlp-down-weight') {
          text = `Weight Down: in_${row} &rarr; out_${col}`;
        } else if (type === 'mlp-down-bias') {
          text = `Bias Down | Ch: ${parseInt(col) + 1}`;
        } else if (type === 'mlp-down-output') {
          const rowToken = cell.getAttribute('data-row-token');
          text = `Output Y: "${rowToken}" (Token ${parseInt(row) + 1}) | Ch: ${parseInt(col) + 1}`;
        } else if (type === 'qkv-concat') {
          const rowToken = cell.getAttribute('data-row-token');
          const segment = cell.getAttribute('data-segment').toUpperCase();
          const head = Math.floor(parseInt(col) / 3) + 1;
          text = `Concatenated QKV (${segment}) | Token: "${rowToken}" (t=${parseInt(row)+1}) | Head ${head} | Col: ${col}`;
        } else if (type === 'qkv-head') {
          const rowToken = cell.getAttribute('data-row-token');
          const segment = cell.getAttribute('data-segment').toUpperCase();
          const head = parseInt(cell.getAttribute('data-head')) + 1;
          text = `Head ${head} (${segment}) | Token: "${rowToken}" (t=${parseInt(row)+1}) | Dim: ${parseInt(col)+1}/8`;
        } else if (type === 'concat-head') {
          const rowToken = cell.getAttribute('data-row-token');
          const head = parseInt(cell.getAttribute('data-head')) + 1;
          text = `Head ${head} Output | Token: "${rowToken}" (t=${parseInt(row)+1}) | Local Col: ${col}`;
        } else if (type === 'concat-tensor') {
          const rowToken = cell.getAttribute('data-row-token');
          const head = Math.floor(parseInt(col) / 6) + 1;
          text = `Concatenated Channels | Token: "${rowToken}" (t=${parseInt(row)+1}) | Head ${head} | Global Col: ${col}`;
        } else {
          if (row !== null) {
            text += `Row: ${row}, `;
          }
          text += `Col: ${col}`;
        }

        if (val !== null) {
          text += ` | Val: ${val}`;
        }
        cellTooltip.innerHTML = text;
        cellTooltip.style.display = 'block';
        
        const rect = cell.getBoundingClientRect();
        const tooltipRect = cellTooltip.getBoundingClientRect();
        const top = window.scrollY + rect.top - tooltipRect.height - 6;
        const left = window.scrollX + rect.left + (rect.width / 2) - (tooltipRect.width / 2);
        cellTooltip.style.top = `${top}px`;
        cellTooltip.style.left = `${left}px`;
      } else {
        cellTooltip.style.display = 'none';
      }
    }
  });

  inspectorEl.addEventListener('mouseout', (e) => {
    inspectorEl.querySelectorAll('.cell.col-highlighted').forEach(c => {
      c.classList.remove('col-highlighted');
    });
    const cellTooltip = document.querySelector('.cell-tooltip');
    if (cellTooltip) {
      cellTooltip.style.display = 'none';
    }
  });

  // Initialize Tab switching
  initTabSwitching();

  // Distributed controls change listeners
  document.getElementById('param-dp').addEventListener('input', (e) => {
    distState.dp = parseInt(e.target.value);
    document.getElementById('val-dp').innerText = distState.dp;
    updateDistributedView();
  });

  document.getElementById('param-tp').addEventListener('input', (e) => {
    distState.tp = parseInt(e.target.value);
    document.getElementById('val-tp').innerText = distState.tp;
    updateDistributedView();
  });

  document.getElementById('param-pp').addEventListener('input', (e) => {
    distState.pp = parseInt(e.target.value);
    document.getElementById('val-pp').innerText = distState.pp;
    updateDistributedView();
  });

  const accSelect = document.getElementById('dist-accelerator-select');
  if (accSelect) {
    accSelect.addEventListener('change', (e) => {
      distState.selectedAccelerator = e.target.value;
      updateDistributedView();
    });
  }

  const paramDistB = document.getElementById('param-dist-b');
  const paramDistT = document.getElementById('param-dist-t');

  if (paramDistB) {
    paramDistB.addEventListener('input', (e) => {
      const val = parseInt(e.target.value);
      document.getElementById('val-dist-b').innerText = val;
      const paramB = document.getElementById('param-b');
      if (paramB) {
        paramB.value = val;
        updateModelCalculations();
      }
    });
  }

  if (paramDistT) {
    paramDistT.addEventListener('input', (e) => {
      const idx = parseInt(e.target.value);
      distState.T = CONTEXT_LENGTH_VALUES[idx];
      document.getElementById('val-dist-t').innerText = CONTEXT_LENGTH_LABELS[idx];
      updateDistributedView();
    });
  }
}

function highlightFlow(nodeKey) {
  let cleanKey = nodeKey.replace(/_/g, '-');
  if (['raw-input', 'tokenizer', 'tokenized-strings', 'token-ids'].includes(cleanKey)) {
    cleanKey = 'tokenizer';
  }
  document.querySelectorAll(`.path-${cleanKey}`).forEach(path => {
    path.classList.add('active-flow');
  });
}

function clearFlows() {
  document.querySelectorAll('.flow-path').forEach(path => {
    path.classList.remove('active-flow');
  });
}

function highlightMatchingShapes(nodeKey) {
  // Highlights corresponding shape annotations inside the SVG diagram for visual clarity
  let targetShapes = [];
  if (nodeKey === 'token_embed' || nodeKey === 'position_embed' || nodeKey === 'node-add-base') {
    targetShapes = ['btc', 'tc', 'bt'];
  } else if (nodeKey === 'linear_c3c' || nodeKey === 'linear_qkv_gqa') {
    targetShapes = ['btc', 'bt_c3'];
  } else if (nodeKey === 'attn_head' || nodeKey === 'attn_head_gqa') {
    targetShapes = ['bt_ch', 'bt_c3'];
  } else if (nodeKey === 'attn_slice' || nodeKey === 'attn_slice_rope') {
    targetShapes = ['bt_c3', 'bt_ch'];
  } else if (nodeKey === 'concat') {
    targetShapes = ['bt_ch', 'btc'];
  } else if (nodeKey === 'linear_cc') {
    targetShapes = ['btc'];
  } else if (nodeKey === 'feed_forward' || nodeKey === 'mlp_swiglu') {
    targetShapes = ['btc'];
  } else if (nodeKey === 'linear_cv') {
    targetShapes = ['btc', 'btv'];
  } else if (nodeKey === 'softmax') {
    targetShapes = ['btv'];
  } else if (nodeKey === 'attn_matmul_bottom' || nodeKey === 'attn_scale' || nodeKey === 'attn_mask' || nodeKey === 'attn_softmax') {
    targetShapes = ['btt'];
  } else if (nodeKey === 'attn_matmul_top') {
    targetShapes = ['btt', 'bt_ch'];
  }

  targetShapes.forEach(shape => {
    const el = document.querySelector(`.shape-txt[data-shape="${shape}"]`);
    if (el) el.classList.add('highlighted');
  });
}

function unhighlightShapes() {
  document.querySelectorAll('.shape-txt').forEach(el => {
    el.classList.remove('highlighted');
  });
}



// Dynamic Embedding Heatmap Builder
function generateEmbeddingHeatmapHTML(B, T, V, C) {
  // Demonstration dimensions (C_cols = 128 columns to represent C = 768)
  const C_cols = 128;
  const V_demo = 8; // we show a slice of 8 vocabulary items in W_e

  const vocabLabels = ["is", "AI", "a", "double", "edged", "Fox", "jump", "over"];
  const vocabIDs = [318, 8667, 257, 1421, 18501, 21430, 11452, 625];

  // Helper to generate deterministic weights for a row (generates realistic grayscale feature waves)
  function getRowWeights(rowIdx, count) {
    const weights = [];
    for (let i = 0; i < count; i++) {
      const val = Math.sin((i + rowIdx * 17) * 0.2) * Math.cos((i - rowIdx * 11) * 0.09);
      const opacity = 0.02 + ((val + 1.0) / 2.0) * 0.96;
      weights.push(opacity);
    }
    return weights;
  }

  // STEP 1: One-Hot Input Tracks (renders BPE lookup indices as active dots in 50257 bar)
  function makeOneHotTracks(batchIdx) {
    let tracksHTML = '';
    const tokenLabels = batchIdx === 0 
      ? ["AI", "is", "a", "double", "edged", "model", "input", "tokens"] 
      : ["Fox", "jump", "over", "<pad>", "<pad>", "pad", "pad", "pad"];
      
    const tokenIDs = batchIdx === 0
      ? [8667, 318, 257, 1421, 18501]
      : [21430, 11452, 625, 50256, 50256];

    for (let t = 0; t < T; t++) {
      const label = tokenLabels[t] || `t_${t+1}`;
      const id = tokenIDs[t] !== undefined ? tokenIDs[t] : (t * 271) % V;
      // Position percentage: id / V
      const pct = (id / V) * 100;
      
      tracksHTML += `
        <div class="vis-one-hot-track">
          <span class="track-label">"${label}"</span>
          <div class="track-bar">
            <span class="track-dot" style="left: ${pct}%"></span>
          </div>
          <span class="track-index">${id}</span>
        </div>
      `;
    }
    return tracksHTML;
  }

  // STEP 3: Output Embedding Grids (Grayscale Heatmaps)
  function makeOutputGrid(batchIdx) {
    let rowsHTML = '';
    const tokenIDs = batchIdx === 0
      ? [8667, 318, 257, 1421, 18501]
      : [21430, 11452, 625, 50256, 50256];

    for (let t = 0; t < T; t++) {
      const id = tokenIDs[t] !== undefined ? tokenIDs[t] : (t * 271) % V;
      // Determine a pseudo-row index in W_e based on the ID for rendering colors
      const mapIdx = id % V_demo;
      const opacities = getRowWeights(mapIdx, C_cols);
      
      let cellsHTML = '';
      for (let c = 0; c < C_cols; c++) {
        cellsHTML += `<span class="cell" style="background-color: rgba(255, 255, 255, ${opacities[c]})"></span>`;
      }
      rowsHTML += `
        <div class="vis-matrix-row">
          <span class="row-label" style="width: 15px;">t_${t+1}</span>
          <div class="cells">${cellsHTML}</div>
        </div>
      `;
    }
    return rowsHTML;
  }

  // Build Batch Blocks HTML
  let oneHotBatchesHTML = '';
  let outputBatchesHTML = '';
  const maxB = Math.min(B, 3);
  
  for (let b = 0; b < maxB; b++) {
    oneHotBatchesHTML += `
      <div class="batch-block" style="min-width: 100%;">
        <div class="batch-sub-title">Batch ${b + 1} Input Sequence</div>
        <div class="vis-matrix-grid" style="gap: 5px; padding: 8px;">
          ${makeOneHotTracks(b)}
        </div>
      </div>
    `;
    outputBatchesHTML += `
      <div class="batch-block" style="min-width: 100%;">
        <div class="batch-sub-title">Batch ${b + 1} Embeddings</div>
        <div class="vis-matrix-grid">${makeOutputGrid(b)}</div>
      </div>
    `;
  }
  
  if (B > 3) {
    oneHotBatchesHTML += `<div class="vis-dots-note">&bull;&bull;&bull; + ${B - 3} batches</div>`;
    outputBatchesHTML += `<div class="vis-dots-note">&bull;&bull;&bull; + ${B - 3} batches</div>`;
  }

  // STEP 2: Weight Matrix W_e (V_demo slice)
  let weightRowsHTML = '';
  for (let v = 0; v < V_demo; v++) {
    const label = vocabLabels[v];
    const id = vocabIDs[v];
    const opacities = getRowWeights(v, C_cols);
    let cellsHTML = '';
    for (let c = 0; c < C_cols; c++) {
      cellsHTML += `<span class="cell" style="background-color: rgba(255, 255, 255, ${opacities[c]})"></span>`;
    }
    weightRowsHTML += `
      <div class="vis-matrix-row">
        <span class="row-label" style="width: 48px; font-size: 7px; color: var(--text-secondary);">"${label}" [${id}]</span>
        <div class="cells">${cellsHTML}</div>
      </div>
    `;
  }

  return `
    <div class="embed-vis-container">
      <div class="vis-title">Batch Embedding lookup: one_hot(x) &times; W_e</div>
      
      <div style="display: flex; flex-direction: column; gap: 10px; width: 100%;">
        
        <!-- STEP 1: Input Sparse Tracks -->
        <div class="tensor-section">
          <div class="vis-vector-label" style="text-align: left; font-size: 8.5px; font-weight: bold; margin-bottom: 2px; color: var(--accent-color)">
            1. One-Hot Input Tensor (B, T, V) &rarr; (${B}, ${T}, ${V})
          </div>
          <div style="display: flex; flex-direction: column; gap: 8px; width: 100%;">
            ${oneHotBatchesHTML}
          </div>
        </div>
        
        <!-- operator -->
        <div style="text-align: center; font-size: 12px; font-weight: bold; color: var(--text-muted); margin: -4px 0;">&times;</div>
        
        <!-- STEP 2: Weight Matrix -->
        <div class="tensor-section">
          <div class="vis-matrix-label" style="text-align: left; font-size: 8.5px; font-weight: bold; margin-bottom: 2px; color: var(--accent-color)">
            2. Weight Matrix W_e (V, C) &rarr; (${V}, ${C})
          </div>
          <div class="vis-matrix-grid">
            ${weightRowsHTML}
          </div>
          <div class="vis-dots-note" style="margin-top: 1px;">&bull;&bull;&bull; (${V - V_demo} more rows &times; ${C} columns)</div>
        </div>
        
        <!-- operator -->
        <div style="text-align: center; font-size: 12px; font-weight: bold; color: var(--text-muted); margin: -4px 0;">=</div>
        
        <!-- STEP 3: Output Tensor -->
        <div class="tensor-section">
          <div class="vis-output-label" style="text-align: left; font-size: 8.5px; font-weight: bold; margin-bottom: 2px; color: #10b981">
            3. Dense Output Embedding Tensor (B, T, C) &rarr; (${B}, ${T}, ${C})
          </div>
          <div style="display: flex; flex-direction: column; gap: 8px; width: 100%;">
            ${outputBatchesHTML}
          </div>
        </div>
        
      </div>
    </div>
  `;
}

function getCustomVisualizationHTML(nodeKey, state) {
  if (nodeKey === 'token_embed') {
    return generateEmbeddingHeatmapHTML(state.B, state.T, state.V, state.C);
  }
  if (nodeKey === 'position_embed') {
    return generatePositionEmbeddingHTML(state.B, state.T, state.C);
  }
  if (nodeKey === 'attn_slice') {
    return generateQkvSliceVisHTML(state);
  }
  if (nodeKey === 'concat') {
    return generateConcatVisHTML(state);
  }
  if (['linear_c3c', 'linear_qkv_gqa', 'linear_cc', 'linear_cv'].includes(nodeKey)) {
    return generateLinearProjHTML(nodeKey, state);
  }
  if (nodeKey === 'attn_slice' || nodeKey === 'attn_slice_rope') {
    return generateQkvSliceVisHTML(state);
  }
  if (nodeKey === 'feed_forward') {
    return generateMLPProjHTML(state);
  }
  if (nodeKey === 'mlp_swiglu') {
    return generateSwiGLUProjHTML(state);
  }
  if (['attn_head', 'attn_head_gqa', 'attn_matmul_bottom', 'attn_scale', 'attn_mask', 'attn_softmax', 'attn_matmul_top'].includes(nodeKey)) {
    return generateAttentionVisHTML(nodeKey, state);
  }
  if (['layernorm_bottom', 'rmsnorm_bottom', 'layernorm_1', 'layernorm_2', 'layernorm_mid', 'rmsnorm_mid', 'layernorm_top', 'rmsnorm_top'].includes(nodeKey)) {
    return generateLayerNormVisHTML(nodeKey, state);
  }
  if (nodeKey === 'softmax') {
    return generateSoftmaxVisHTML(state);
  }
  return null;
}

// 1. Position Embedding Visualizer
function generatePositionEmbeddingHTML(B, T, C) {
  const C_cols = 128;
  const T_max = 1024;
  
  function getPosWeights(posIdx, count) {
    const weights = [];
    for (let i = 0; i < count; i++) {
      const val = Math.sin((i + posIdx * 23) * 0.18) * Math.cos((i - posIdx * 13) * 0.07);
      weights.push(0.02 + ((val + 1.0) / 2.0) * 0.96);
    }
    return weights;
  }

  let posTracksHTML = '';
  for (let t = 0; t < T; t++) {
    const pct = (t / T_max) * 100;
    posTracksHTML += `
      <div class="vis-one-hot-track">
        <span class="track-label">Pos ${t}</span>
        <div class="track-bar">
          <span class="track-dot" style="left: ${pct}%"></span>
        </div>
        <span class="track-index">${t}</span>
      </div>
    `;
  }

  let weightRowsHTML = '';
  const showRows = 6;
  for (let v = 0; v < showRows; v++) {
    const opacities = getPosWeights(v, C_cols);
    let cellsHTML = '';
    for (let c = 0; c < C_cols; c++) {
      cellsHTML += `<span class="cell" style="background-color: rgba(255, 255, 255, ${opacities[c]})"></span>`;
    }
    weightRowsHTML += `
      <div class="vis-matrix-row">
        <span class="row-label" style="width: 32px; font-size: 7px; color: var(--text-secondary);">W_p[${v}]</span>
        <div class="cells">${cellsHTML}</div>
      </div>
    `;
  }

  let outputRowsHTML = '';
  for (let t = 0; t < T; t++) {
    const opacities = getPosWeights(t, C_cols);
    let cellsHTML = '';
    for (let c = 0; c < C_cols; c++) {
      cellsHTML += `<span class="cell" style="background-color: rgba(255, 255, 255, ${opacities[c]})"></span>`;
    }
    outputRowsHTML += `
      <div class="vis-matrix-row">
        <span class="row-label" style="width: 15px;">t_${t+1}</span>
        <div class="cells">${cellsHTML}</div>
      </div>
    `;
  }

  return `
    <div class="embed-vis-container">
      <div class="vis-title">Learned Position Embedding Lookup</div>
      <div style="display: flex; flex-direction: column; gap: 8px; width: 100%;">
        
        <div class="tensor-section">
          <div class="vis-vector-label" style="text-align: left; font-size: 8px; font-weight: bold; color: var(--accent-color)">
            1. One-Hot Position Tensor (T, 1024) &rarr; (${T}, 1024)
          </div>
          <div class="vis-matrix-grid" style="gap: 5px; padding: 8px;">
            ${posTracksHTML}
          </div>
        </div>
        
        <div style="text-align: center; font-size: 10px; color: var(--text-muted);">&times;</div>
        
        <div class="tensor-section">
          <div class="vis-matrix-label" style="text-align: left; font-size: 8px; font-weight: bold; color: var(--accent-color)">
            2. Position Weights W_p (MaxSeqLen, C) &rarr; (1024, ${C})
          </div>
          <div class="vis-matrix-grid">
            ${weightRowsHTML}
          </div>
          <div class="vis-dots-note">&bull;&bull;&bull; (1018 more rows)</div>
        </div>
        
        <div style="text-align: center; font-size: 10px; color: var(--text-muted);">=</div>
        
        <div class="tensor-section">
          <div class="vis-output-label" style="text-align: left; font-size: 8px; font-weight: bold; color: #10b981">
            3. Position Embedding Outputs (T, C) &rarr; (${T}, ${C})
          </div>
          <div class="vis-matrix-grid">
            ${outputRowsHTML}
      </div>
    </div>
  `;
}

// 2. QKV Slicing & Reshaping Visualizer
function generateQkvSliceVisHTML(state) {
  const headColors = [
    'rgb(239, 68, 68)',   // Red
    'rgb(249, 115, 22)',  // Orange
    'rgb(245, 158, 11)',  // Amber
    'rgb(234, 179, 8)',   // Yellow
    'rgb(132, 204, 22)',  // Lime
    'rgb(34, 197, 94)',   // Green
    'rgb(6, 182, 212)',   // Cyan
    'rgb(59, 130, 246)',  // Blue
    'rgb(99, 102, 241)',  // Indigo
    'rgb(139, 92, 246)',  // Purple
    'rgb(217, 70, 239)',  // Magenta
    'rgb(236, 72, 153)'   // Pink
  ];

  function getVals(rowIdx, count, scale = 1.0) {
    const vals = [];
    for (let i = 0; i < count; i++) {
      const base = Math.sin((i + rowIdx * 17) * 0.15) * 1.4 + Math.cos((i - rowIdx * 9) * 0.3) * 0.7;
      vals.push(0.02 + ((base + 2.0) / 4.0) * 0.96 * scale);
    }
    return vals;
  }

  const tokenLabels = ["AI", "is", "a", "double", "edged"];
  function getConcatenatedHeadBorder(c, t, maxT) {
    const headIdx = Math.floor(c / 3); // 0 to 11
    const headColor = headColors[headIdx];
    
    const isLeft = (c % 3 === 0);
    const isRight = (c % 3 === 2);
    const isTop = (t === 0);
    const isBottom = (t === maxT - 1);
    
    const tB = isTop ? headColor : 'transparent';
    const bB = isBottom ? headColor : 'transparent';
    const lB = isLeft ? headColor : 'transparent';
    const rB = isRight ? headColor : 'transparent';
    
    return `border-top: 1.2px solid ${tB}; border-bottom: 1.2px solid ${bB}; border-left: 1.2px solid ${lB}; border-right: 1.2px solid ${rB};`;
  }

  // 1. Concatenated QKV Tensor (108 narrow columns total, Q=36, K=36, V=36)
  const C_seg = 36;
  const C_cols = C_seg * 3;
  let qkvRowsHTML = '';
  
  for (let t = 0; t < state.T; t++) {
    const opacities = getVals(t, C_cols);
    const label = tokenLabels[t] || `t_${t+1}`;
    
    // Q Segment: 36 blue td cells
    let qSegmentCells = '';
    for (let c = 0; c < C_seg; c++) {
      qSegmentCells += `<td class="cell" data-type="qkv-concat" data-segment="q" data-row="${t}" data-col="${c}" data-row-token="${label}" style="background-color: rgba(96, 165, 250, ${opacities[c]}); height: 8px; padding: 0; border-radius: 0px !important; width: 2px; min-width: 2px; max-width: 2px; ${getConcatenatedHeadBorder(c, t, state.T)}"></td>`;
    }

    // K Segment: 36 green td cells
    let kSegmentCells = '';
    for (let c = 0; c < C_seg; c++) {
      const idx = C_seg + c;
      kSegmentCells += `<td class="cell" data-type="qkv-concat" data-segment="k" data-row="${t}" data-col="${c}" data-row-token="${label}" style="background-color: rgba(52, 211, 153, ${opacities[idx]}); height: 8px; padding: 0; border-radius: 0px !important; width: 2px; min-width: 2px; max-width: 2px; ${getConcatenatedHeadBorder(c, t, state.T)}"></td>`;
    }

    // V Segment: 36 purple td cells
    let vSegmentCells = '';
    for (let c = 0; c < C_seg; c++) {
      const idx = C_seg * 2 + c;
      vSegmentCells += `<td class="cell" data-type="qkv-concat" data-segment="v" data-row="${t}" data-col="${c}" data-row-token="${label}" style="background-color: rgba(167, 139, 250, ${opacities[idx]}); height: 8px; padding: 0; border-radius: 0px !important; width: 2px; min-width: 2px; max-width: 2px; ${getConcatenatedHeadBorder(c, t, state.T)}"></td>`;
    }

    qkvRowsHTML += `
      <tr style="height: 8px; border: none; padding: 0; margin: 0;">
        <td style="width: 32px; font-size: 7px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px; overflow: hidden; white-space: nowrap;">"${label}"</td>
        ${qSegmentCells}
        <td style="width: 2px; background: transparent; border: none; padding: 0;"></td>
        ${kSegmentCells}
        <td style="width: 2px; background: transparent; border: none; padding: 0;"></td>
        ${vSegmentCells}
      </tr>
    `;
  }

  // 2. 12 Sliced parallel Head Heatmaps
  let headsHTML = '';
  for (let h = 0; h < 12; h++) {
    let rowsHTML = '';
    for (let t = 0; t < state.T; t++) {
      const opacities = getVals(h * 5 + t, 24); // 24 columns for this token row
      const label = tokenLabels[t] || `t_${t+1}`;
      
      let qCells = '';
      let kCells = '';
      let vCells = '';
      for (let c = 0; c < 8; c++) {
        qCells += `<span class="cell" data-type="qkv-head" data-head="${h}" data-segment="q" data-row="${t}" data-col="${c}" data-row-token="${label}" style="background-color: rgba(96, 165, 250, ${opacities[c]}); flex: 1; min-width: 0; width: auto; height: 5px; border-radius: 0;"></span>`;
        kCells += `<span class="cell" data-type="qkv-head" data-head="${h}" data-segment="k" data-row="${t}" data-col="${c}" data-row-token="${label}" style="background-color: rgba(52, 211, 153, ${opacities[8 + c]}); flex: 1; min-width: 0; width: auto; height: 5px; border-radius: 0;"></span>`;
        vCells += `<span class="cell" data-type="qkv-head" data-head="${h}" data-segment="v" data-row="${t}" data-col="${c}" data-row-token="${label}" style="background-color: rgba(167, 139, 250, ${opacities[16 + c]}); flex: 1; min-width: 0; width: auto; height: 5px; border-radius: 0;"></span>`;
      }

      rowsHTML += `
        <div style="display: flex; align-items: center; margin-bottom: 1.5px; width: 100%;">
          <span style="width: 20px; font-size: 6px; color: var(--text-muted); text-align: right; margin-right: 3px; font-family: var(--font-mono); white-space: nowrap;">"${label}"</span>
          <div style="display: flex; flex: 3; gap: 0; border: 0.6px solid rgba(255,255,255,0.06); border-radius: 0; overflow: hidden; width: 100%;">
            <div style="display: flex; flex: 1; gap: 0; border-right: 0.6px solid rgba(255,255,255,0.1);">${qCells}</div>
            <div style="display: flex; flex: 1; gap: 0; border-right: 0.6px solid rgba(255,255,255,0.1);">${kCells}</div>
            <div style="display: flex; flex: 1; gap: 0;">${vCells}</div>
          </div>
        </div>
      `;
    }

    headsHTML += `
      <div style="background: rgba(15, 23, 42, 0.45); border: 1.5px solid ${headColors[h]}; border-radius: 0; padding: 5px; display: flex; flex-direction: column; gap: 3px; box-shadow: 0 2px 8px rgba(0,0,0,0.25);">
        <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 0.8px solid rgba(255,255,255,0.08); padding-bottom: 2px; margin-bottom: 1px;">
          <span style="font-size: 8px; font-weight: bold; color: ${headColors[h]};">Head ${h+1}</span>
          <span style="font-size: 6px; color: var(--text-muted); font-family: var(--font-mono);">d_k = 64</span>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 5.5px; font-weight: 600; font-family: var(--font-mono); text-align: center; color: var(--text-muted); margin-bottom: 1px;">
          <span style="flex: 1; color: #60a5fa; margin-left: 23px;">Q</span>
          <span style="flex: 1; color: #34d399;">K</span>
          <span style="flex: 1; color: #a78bfa;">V</span>
        </div>
        <div style="display: flex; flex-direction: column; width: 100%;">
          ${rowsHTML}
        </div>
      </div>
    `;
  }

  return `
    <div class="embed-vis-container" style="gap: 8px; max-height: 480px; overflow-y: auto; padding-right: 2px;">
      <div class="vis-title">Sliced Q, K, V Attention Heads Breakout</div>
      
      <div style="display: flex; flex-direction: column; gap: 8px; width: 100%;">
        
        <!-- STEP 1: Input Concatenated Tensor -->
        <div class="tensor-section">
          <div class="vis-vector-label" style="text-align: left; font-size: 8px; font-weight: bold; color: var(--accent-color)">
            1. Concatenated QKV Tensor (${state.B}, ${state.T}, 3C) &rarr; (${state.B}, ${state.T}, ${state.C * 3})
          </div>
          <div style="display: flex; width: 220px; margin-left: 38px; font-family: var(--font-mono); font-size: 7px; font-weight: bold; margin-bottom: 2px; text-align: center; color: var(--text-muted);">
            <span style="flex: 1; color: #60a5fa;">Q</span>
            <span style="flex: 1; color: #34d399;">K</span>
            <span style="flex: 1; color: #a78bfa;">V</span>
          </div>
          <div class="vis-matrix-grid" style="gap: 0px; padding: 6px; width: 264px; border-radius: 0px !important;">
            <table style="border-collapse: collapse; border-spacing: 0; width: 100%; border: none; background: transparent; table-layout: fixed; padding: 0; margin: 0; border-radius: 0px !important;">
              <tbody>
                ${qkvRowsHTML}
              </tbody>
            </table>
          </div>
        </div>

        <div style="text-align: center; font-size: 10px; color: var(--text-muted); margin: -2px 0;">&darr; Slice along channel axis into 12 heads</div>
        
        <!-- STEP 2: 12 Parallel Heads -->
        <div class="tensor-section">
          <div class="vis-vector-label" style="text-align: left; font-size: 8px; font-weight: bold; color: var(--accent-color); margin-bottom: 4px;">
            2. Reshaped Head Activations: 12 parallel heads (each d_k = ${state.C / 12})
          </div>
          <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 6px; width: 100%;">
            ${headsHTML}
          </div>
        </div>
        
      </div>
    </div>
  `;
}

// 2.5. Attention Heads Concatenation Visualizer
function generateConcatVisHTML(state) {
  const tokenLabels = ["AI", "is", "a", "double", "edged"];

  // Gorgeous 12-color palette for attention heads
  const headColors = [
    '#3b82f6', // Blue
    '#10b981', // Emerald
    '#8b5cf6', // Violet
    '#f59e0b', // Amber
    '#ec4899', // Pink
    '#06b6d4', // Cyan
    '#f43f5e', // Rose
    '#14b8a6', // Teal
    '#a855f7', // Purple
    '#84cc16', // Lime
    '#f97316', // Orange
    '#6366f1'  // Indigo
  ];

  // Helper to generate deterministic wave values
  function getVals(rowIdx, count, scale = 1.0) {
    const vals = [];
    for (let i = 0; i < count; i++) {
      const base = Math.sin((i + rowIdx * 17) * 0.15) * 1.4 + Math.cos((i - rowIdx * 9) * 0.3) * 0.7;
      vals.push(0.02 + ((base + 2.0) / 4.0) * 0.96 * scale);
    }
    return vals;
  }

  // 1. Parallel Heads: 12 head boxes (5 x 6)
  let headsHTML = '';
  for (let h = 0; h < 12; h++) {
    let rowsHTML = '';
    for (let r = 0; r < 5; r++) {
      const ops = getVals(r + h * 7, 6);
      const label = tokenLabels[r] || `t_${r+1}`;
      let cells = '';
      for (let c = 0; c < 6; c++) {
        cells += `<td class="cell" data-type="concat-head" data-head="${h}" data-row="${r}" data-col="${c}" data-row-token="${label}" style="background-color: rgba(6, 182, 212, ${ops[c]}); height: 5px; width: 4px; padding: 0; border: none; border-radius: 0; cursor: pointer;"></td>`;
      }
      rowsHTML += `<tr style="height: 5px; padding: 0; margin: 0; border: none;">${cells}</tr>`;
    }
    headsHTML += `
      <div style="display: flex; flex-direction: column; align-items: center; background: rgba(15,23,42,0.3); border: 0.8px solid rgba(255,255,255,0.06); padding: 3px; border-radius: 2px;">
        <div style="font-size: 5.5px; color: var(--text-muted); margin-bottom: 2px; font-family: var(--font-mono); color: ${headColors[h]}; font-weight: bold;">Head ${h+1}</div>
        <table style="border-collapse: collapse; border-spacing: 0; border: 0.8px solid ${headColors[h]}; background: transparent; padding: 0; margin: 0;">
          <tbody>${rowsHTML}</tbody>
        </table>
      </div>
    `;
  }

  // 2. Concatenated Tensor table (5 x 72)
  let rowsConcatHTML = '';
  for (let r = 0; r < 5; r++) {
    const ops = getVals(r + 17, 72);
    const label = tokenLabels[r] || `t_${r+1}`;
    let cells = '';
    for (let c = 0; c < 72; c++) {
      const headIdx = Math.floor(c / 6);
      const headColor = headColors[headIdx];
      
      // Bounding box border styles using distinct colors
      let borderStyle = 'border: none;';
      const topB = r === 0 ? `border-top: 1px solid ${headColor};` : '';
      const bottomB = r === 4 ? `border-bottom: 1px solid ${headColor};` : '';
      const leftB = c % 6 === 0 ? `border-left: 1.2px solid ${headColor};` : '';
      const rightB = c % 6 === 5 ? `border-right: 1.2px solid ${headColor};` : '';
      
      if (topB || bottomB || leftB || rightB) {
        borderStyle = `${topB} ${bottomB} ${leftB} ${rightB}`;
      }

      cells += `<td class="cell" data-type="concat-tensor" data-row="${r}" data-col="${c}" data-row-token="${label}" style="background-color: rgba(6, 182, 212, ${ops[c]}); height: 8px; padding: 0; border-radius: 0px !important; width: 1.5px; min-width: 1.5px; max-width: 1.5px; ${borderStyle}; cursor: pointer;"></td>`;
    }
    rowsConcatHTML += `
      <tr style="height: 8px; border: none; padding: 0; margin: 0;">
        <td style="width: 32px; font-size: 7px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px; overflow: hidden; white-space: nowrap;">"${label}"</td>
        ${cells}
      </tr>
    `;
  }

  return `
    <div class="embed-vis-container" style="gap: 8px; max-height: 480px; overflow-y: auto; padding-right: 2px;">
      <div class="vis-title">Attention Heads Concatenation</div>
      <div class="vis-subtitle" style="font-size: 7.5px; color: var(--text-secondary); margin-bottom: 2px;">
        Concatenates the 12 parallel attention head vectors back into a single sequence tensor of shape (B, T, C).
      </div>
      
      <div style="display: flex; flex-direction: column; gap: 8px; width: 100%;">
        <!-- STEP 1: Parallel Heads -->
        <div class="tensor-section">
          <div class="vis-vector-label" style="text-align: left; font-size: 8px; font-weight: bold; color: var(--accent-color); margin-bottom: 4px;">
            1. Parallel Heads: 12 heads (each T &times; d_k = 5 &times; 64)
          </div>
          <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; width: 100%;">
            ${headsHTML}
          </div>
        </div>
        
        <div style="text-align: center; font-size: 10px; color: var(--text-muted); margin: -2px 0;">&darr; Concatenate along channel axis</div>
        
        <!-- STEP 2: Concatenated Tensor -->
        <div class="tensor-section">
          <div class="vis-vector-label" style="text-align: left; font-size: 8px; font-weight: bold; color: var(--accent-color)">
            2. Concatenated Tensor (B, T, C) &rarr; (${state.B}, ${state.T}, ${state.C})
          </div>
          <div style="display: flex; width: 108px; margin-left: 38px; font-family: var(--font-mono); font-size: 6px; font-weight: bold; margin-bottom: 2px; text-align: center; color: var(--text-muted);">
            <span style="flex: 1; color: #06b6d4;">Concatenated Channels (768)</span>
          </div>
          <div class="vis-matrix-grid" style="gap: 0px; padding: 6px; width: 152px; border-radius: 0px !important;">
            <table style="border-collapse: collapse; border-spacing: 0; width: 100%; border: none; background: transparent; table-layout: fixed; padding: 0; margin: 0; border-radius: 0px !important;">
              <tbody>
                ${rowsConcatHTML}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  `;
}

// 3. Dense Linear Projection (Layer projection weights lookup)
function generateLinearProjHTML(nodeKey, state) {
  let C_out = state.C;
  let labelIn = 'C';
  let labelOut = 'C';

  const C_in = state.C;

  let title = 'Linear Projection (Dense MatMul + Bias)';

  if (nodeKey === 'linear_cc') {
    title = 'Attention Output Projection (Linear)';
  } else if (nodeKey === 'linear_c3c') {
    title = 'QKV Linear Projection (Dense Projection)';
  } else if (nodeKey === 'feed_forward') {
    title = 'Feed Forward MLP Projection';
  } else if (nodeKey === 'linear_cv') {
    title = 'LM Head Projection (Logits Dense Projection)';
  }

  if (nodeKey === 'linear_c3c') {
    C_out = state.C * 3;
    labelOut = '3C';
  } else if (nodeKey === 'feed_forward') {
    C_out = state.C * 4; // Up projection simulation
    labelOut = '4C';
  } else if (nodeKey === 'linear_cv') {
    C_out = state.V;
    labelOut = 'V';
  }

  const C_in_cols = 64;
  const C_out_cols = 128;

  function getWeights(rowIdx, count) {
    const weights = [];
    for (let i = 0; i < count; i++) {
      const val = Math.sin((i - rowIdx * 9) * 0.22) * Math.cos((i + rowIdx * 14) * 0.08);
      weights.push(0.02 + ((val + 1.0) / 2.0) * 0.96);
    }
    return weights;
  }

  // Generate deterministic bias vector weights
  const biasVals = [];
  for (let i = 0; i < C_out_cols; i++) {
    const bVal = Math.sin(i * 0.31) * 0.18; // centered around 0.0
    biasVals.push(0.02 + ((bVal + 0.3) / 0.6) * 0.96);
  }

  // Input Grid (B, T, C_in)
  let inputRowsHTML = '';
  for (let t = 0; t < state.T; t++) {
    const opacities = getWeights(t, C_in_cols);
    let cellsHTML = '';
    for (let c = 0; c < C_in_cols; c++) {
      cellsHTML += `<span class="cell" data-type="input" data-row="${t}" data-col="${c}" data-val="${opacities[c].toFixed(3)}" style="background-color: rgba(255, 255, 255, ${opacities[c]}); border-radius: 0 !important; width: 4px; height: 8px; margin: 0;"></span>`;
    }
    inputRowsHTML += `
      <tr style="height: 8px; border: none; padding: 0; margin: 0;">
        <td style="width: 25px; font-size: 7px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px;">t_${t+1}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  // Weight Matrix Slice (C_in_cols x C_out_cols)
  let weightRowsHTML = '';
  const showRows = 6;
  for (let r = 0; r < showRows; r++) {
    const opacities = getWeights(r + 5, C_out_cols);
    let cellsHTML = '';
    for (let c = 0; c < C_out_cols; c++) {
      cellsHTML += `<span class="cell" data-type="weight" data-row="${r}" data-col="${c}" data-val="${opacities[c].toFixed(3)}" style="background-color: rgba(255, 255, 255, ${opacities[c]}); border-radius: 0 !important; width: 2px; height: 6px; margin: 0;"></span>`;
    }
    weightRowsHTML += `
      <tr style="height: 6px; border: none; padding: 0; margin: 0;">
        <td style="width: 25px; font-size: 7px; color: var(--text-secondary); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 6px;">in_${r}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  // Bias Vector (1, C_out)
  let biasCellsHTML = '';
  for (let c = 0; c < C_out_cols; c++) {
    biasCellsHTML += `<span class="cell" data-type="bias" data-col="${c}" data-val="${biasVals[c].toFixed(3)}" style="background-color: rgba(255, 255, 255, ${biasVals[c]}); border-radius: 0 !important; width: 2px; height: 8px; margin: 0;"></span>`;
  }

  // Output Grid (B, T, C_out)
  let outputRowsHTML = '';
  for (let t = 0; t < state.T; t++) {
    const opacities = getWeights(t + 2, C_out_cols);
    let cellsHTML = '';
    for (let c = 0; c < C_out_cols; c++) {
      cellsHTML += `<span class="cell" data-type="output" data-row="${t}" data-col="${c}" data-val="${opacities[c].toFixed(3)}" style="background-color: rgba(255, 255, 255, ${opacities[c]}); border-radius: 0 !important; width: 2px; height: 8px; margin: 0;"></span>`;
    }
    outputRowsHTML += `
      <tr style="height: 8px; border: none; padding: 0; margin: 0;">
        <td style="width: 25px; font-size: 7px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px;">t_${t+1}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  return `
    <div class="embed-vis-container" style="gap: 8px;">
      <div class="vis-title">${title}</div>
      <div style="display: flex; flex-direction: column; gap: 8px; width: 100%;">
        
        <div class="tensor-section">
          <div class="vis-vector-label" style="text-align: left; font-size: 8px; font-weight: bold; color: var(--accent-color)">
            1. Input Activation X (${state.B}, ${state.T}, ${labelIn}) &rarr; (${state.B}, ${state.T}, ${C_in})
          </div>
          <div class="vis-matrix-grid" style="gap: 0px; padding: 6px; border-radius: 0px !important;">
            <table style="border-collapse: collapse; border-spacing: 0; width: 100%; border: none; background: transparent; table-layout: fixed; padding: 0; margin: 0; border-radius: 0px !important;">
              <tbody>
                ${inputRowsHTML}
              </tbody>
            </table>
          </div>
        </div>
        
        <div style="text-align: center; font-size: 10px; color: var(--text-muted); margin: -4px 0;">&times;</div>
        
        <div class="tensor-section">
          <div class="vis-matrix-label" style="text-align: left; font-size: 8px; font-weight: bold; color: var(--accent-color)">
            2. Projection Weights W (${labelIn}, ${labelOut}) &rarr; (${C_in}, ${C_out})
          </div>
          ${nodeKey === 'linear_c3c' ? `
            <div style="display: flex; margin-left: 25px; font-family: var(--font-mono); font-size: 6.5px; font-weight: bold; margin-bottom: 3px; text-align: center; color: var(--text-secondary);">
              <span style="width: ${(Math.floor(C_out_cols / 3) * 2)}px; flex: none; background: rgba(59, 130, 246, 0.12); border: 1px solid rgba(59, 130, 246, 0.3); border-radius: 3px 0 0 3px; padding: 1px 0; color: #60a5fa;">Q Projection (${state.C})</span>
              <span style="width: ${(Math.floor(C_out_cols / 3) * 2)}px; flex: none; background: rgba(16, 185, 129, 0.12); border-top: 1px solid rgba(16, 185, 129, 0.3); border-bottom: 1px solid rgba(16, 185, 129, 0.3); padding: 1px 0; color: #34d399;">K Projection (${state.C})</span>
              <span style="width: ${(C_out_cols - 2 * Math.floor(C_out_cols / 3)) * 2}px; flex: none; background: rgba(139, 92, 246, 0.12); border: 1px solid rgba(139, 92, 246, 0.3); border-radius: 0 3px 3px 0; padding: 1px 0; color: #a78bfa;">V Projection (${state.C})</span>
            </div>
          ` : ''}
          <div class="vis-matrix-grid" style="gap: 0px; padding: 6px; border-radius: 0px !important;">
            <table style="border-collapse: collapse; border-spacing: 0; width: 100%; border: none; background: transparent; table-layout: fixed; padding: 0; margin: 0; border-radius: 0px !important;">
              <tbody>
                ${weightRowsHTML}
              </tbody>
            </table>
          </div>
          <div class="vis-dots-note">&bull;&bull;&bull; (${C_in - showRows} more rows &times; ${C_out} columns)</div>
        </div>

        <div style="text-align: center; font-size: 10px; color: var(--text-muted); margin: -4px 0;">+</div>
        
        <div class="tensor-section">
          <div class="vis-matrix-label" style="text-align: left; font-size: 8px; font-weight: bold; color: var(--accent-color)">
            3. Bias Vector b (${labelOut}) &rarr; (${C_out})
          </div>
          ${nodeKey === 'linear_c3c' ? `
            <div style="display: flex; margin-left: 25px; font-family: var(--font-mono); font-size: 6.5px; font-weight: bold; margin-bottom: 3px; text-align: center; color: var(--text-secondary);">
              <span style="width: ${(Math.floor(C_out_cols / 3) * 2)}px; flex: none; background: rgba(59, 130, 246, 0.12); border: 1px solid rgba(59, 130, 246, 0.3); border-radius: 3px 0 0 3px; padding: 1px 0; color: #60a5fa;">Q Bias (${state.C})</span>
              <span style="width: ${(Math.floor(C_out_cols / 3) * 2)}px; flex: none; background: rgba(16, 185, 129, 0.12); border-top: 1px solid rgba(16, 185, 129, 0.3); border-bottom: 1px solid rgba(16, 185, 129, 0.3); padding: 1px 0; color: #34d399;">K Bias (${state.C})</span>
              <span style="width: ${(C_out_cols - 2 * Math.floor(C_out_cols / 3)) * 2}px; flex: none; background: rgba(139, 92, 246, 0.12); border: 1px solid rgba(139, 92, 246, 0.3); border-radius: 0 3px 3px 0; padding: 1px 0; color: #a78bfa;">V Bias (${state.C})</span>
            </div>
          ` : ''}
          <div class="vis-matrix-grid" style="gap: 0px; padding: 6px; border-radius: 0px !important;">
            <table style="border-collapse: collapse; border-spacing: 0; width: 100%; border: none; background: transparent; table-layout: fixed; padding: 0; margin: 0; border-radius: 0px !important;">
              <tbody>
                <tr style="height: 8px; border: none; padding: 0; margin: 0;">
                  <td style="width: 25px; font-size: 7px; color: var(--text-secondary); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px;">bias</td>
                  <td style="padding: 0; margin: 0; border: none; line-height: 0;">
                    <div style="display: flex; gap: 0;">${biasCellsHTML}</div>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
        
        <div style="text-align: center; font-size: 10px; color: var(--text-muted); margin: -4px 0;">=</div>
        
        <div class="tensor-section">
          <div class="vis-output-label" style="text-align: left; font-size: 8px; font-weight: bold; color: #10b981">
            4. Output Y = X &middot; W + b
          </div>
          ${nodeKey === 'linear_c3c' ? `
            <div style="display: flex; margin-left: 25px; font-family: var(--font-mono); font-size: 6.5px; font-weight: bold; margin-bottom: 3px; text-align: center; color: var(--text-secondary);">
              <span style="width: ${(Math.floor(C_out_cols / 3) * 2)}px; flex: none; background: rgba(59, 130, 246, 0.12); border: 1px solid rgba(59, 130, 246, 0.3); border-radius: 3px 0 0 3px; padding: 1px 0; color: #60a5fa;">Q Output (${state.C})</span>
              <span style="width: ${(Math.floor(C_out_cols / 3) * 2)}px; flex: none; background: rgba(16, 185, 129, 0.12); border-top: 1px solid rgba(16, 185, 129, 0.3); border-bottom: 1px solid rgba(16, 185, 129, 0.3); padding: 1px 0; color: #34d399;">K Output (${state.C})</span>
              <span style="width: ${(C_out_cols - 2 * Math.floor(C_out_cols / 3)) * 2}px; flex: none; background: rgba(139, 92, 246, 0.12); border: 1px solid rgba(139, 92, 246, 0.3); border-radius: 0 3px 3px 0; padding: 1px 0; color: #a78bfa;">V Output (${state.C})</span>
            </div>
          ` : ''}
          <div class="vis-matrix-grid" style="gap: 0px; padding: 6px; border-radius: 0px !important;">
            <table style="border-collapse: collapse; border-spacing: 0; width: 100%; border: none; background: transparent; table-layout: fixed; padding: 0; margin: 0; border-radius: 0px !important;">
              <tbody>
                ${outputRowsHTML}
              </tbody>
            </table>
          </div>
          <div class="vis-dots-note" style="margin-top: 2px; line-height: 1.25; color: var(--accent-color);">
            * Hover output/bias cells to see the element-wise addition alignment of the channel columns.
          </div>
        </div>
        
      </div>
    </div>
  `;
}

// 3.5 Feed Forward MLP Double Projection (Up & Down)
function generateMLPProjHTML(state) {
  const tokenLabels = ["AI", "is", "a", "double", "edged"];
  const C_in_cols = 64;
  const C_mid_cols = 256;
  const showRows = 6;

  function getWeights(rowIdx, count) {
    const weights = [];
    for (let i = 0; i < count; i++) {
      const val = Math.sin((i - rowIdx * 9) * 0.22) * Math.cos((i + rowIdx * 14) * 0.08);
      weights.push(0.02 + ((val + 1.0) / 2.0) * 0.96);
    }
    return weights;
  }

  // Up projection weights & biases
  const biasValsUp = [];
  for (let i = 0; i < C_mid_cols; i++) {
    const bVal = Math.sin(i * 0.31) * 0.18;
    biasValsUp.push(0.02 + ((bVal + 0.3) / 0.6) * 0.96);
  }

  // Down projection weights & biases
  const biasValsDown = [];
  for (let i = 0; i < C_in_cols; i++) {
    const bVal = Math.cos(i * 0.27) * 0.15;
    biasValsDown.push(0.02 + ((bVal + 0.3) / 0.6) * 0.96);
  }

  // UP-PROJECTION: 1. Input X (B, T, C)
  let upInputHTML = '';
  for (let t = 0; t < state.T; t++) {
    const opacities = getWeights(t, C_in_cols);
    let cellsHTML = '';
    for (let c = 0; c < C_in_cols; c++) {
      cellsHTML += `<span class="cell" data-type="mlp-up-input" data-row="${t}" data-col="${c}" data-val="${opacities[c].toFixed(3)}" data-row-token="${tokenLabels[t]}" style="background-color: rgba(255, 255, 255, ${opacities[c]}); border-radius: 0 !important; width: 4px; height: 8px; margin: 0;"></span>`;
    }
    upInputHTML += `
      <tr style="height: 8px; border: none; padding: 0; margin: 0;">
        <td style="width: 25px; font-size: 7px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px;">t_${t+1}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  // UP-PROJECTION: 2. Weights W_up (C, 4C)
  let upWeightHTML = '';
  for (let r = 0; r < showRows; r++) {
    const opacities = getWeights(r + 5, C_mid_cols);
    let cellsHTML = '';
    for (let c = 0; c < C_mid_cols; c++) {
      cellsHTML += `<span class="cell" data-type="mlp-up-weight" data-row="${r}" data-col="${c}" data-val="${opacities[c].toFixed(3)}" style="background-color: rgba(255, 255, 255, ${opacities[c]}); border-radius: 0 !important; width: 2px; height: 6px; margin: 0;"></span>`;
    }
    upWeightHTML += `
      <tr style="height: 6px; border: none; padding: 0; margin: 0;">
        <td style="width: 25px; font-size: 7px; color: var(--text-secondary); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 6px;">in_${r}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  // UP-PROJECTION: 3. Bias b_up (4C)
  let upBiasCellsHTML = '';
  for (let c = 0; c < C_mid_cols; c++) {
    upBiasCellsHTML += `<span class="cell" data-type="mlp-up-bias" data-col="${c}" data-val="${biasValsUp[c].toFixed(3)}" style="background-color: rgba(255, 255, 255, ${biasValsUp[c]}); border-radius: 0 !important; width: 2px; height: 8px; margin: 0;"></span>`;
  }

  // UP-PROJECTION: 4. Intermediate Output X_up (B, T, 4C)
  let upOutputHTML = '';
  for (let t = 0; t < state.T; t++) {
    const opacities = getWeights(t + 2, C_mid_cols);
    let cellsHTML = '';
    for (let c = 0; c < C_mid_cols; c++) {
      cellsHTML += `<span class="cell" data-type="mlp-up-output" data-row="${t}" data-col="${c}" data-val="${opacities[c].toFixed(3)}" data-row-token="${tokenLabels[t]}" style="background-color: rgba(255, 255, 255, ${opacities[c]}); border-radius: 0 !important; width: 2px; height: 8px; margin: 0;"></span>`;
    }
    upOutputHTML += `
      <tr style="height: 8px; border: none; padding: 0; margin: 0;">
        <td style="width: 25px; font-size: 7px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px;">t_${t+1}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  // DOWN-PROJECTION: 1. Input X_up
  let downInputHTML = '';
  for (let t = 0; t < state.T; t++) {
    const opacities = getWeights(t + 2, C_mid_cols);
    let cellsHTML = '';
    for (let c = 0; c < C_mid_cols; c++) {
      cellsHTML += `<span class="cell" data-type="mlp-down-input" data-row="${t}" data-col="${c}" data-val="${opacities[c].toFixed(3)}" data-row-token="${tokenLabels[t]}" style="background-color: rgba(255, 255, 255, ${opacities[c]}); border-radius: 0 !important; width: 2px; height: 8px; margin: 0;"></span>`;
    }
    downInputHTML += `
      <tr style="height: 8px; border: none; padding: 0; margin: 0;">
        <td style="width: 25px; font-size: 7px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px;">t_${t+1}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  // DOWN-PROJECTION: 2. Weights W_down (4C, C)
  let downWeightHTML = '';
  for (let r = 0; r < showRows; r++) {
    const opacities = getWeights(r + 12, C_in_cols);
    let cellsHTML = '';
    for (let c = 0; c < C_in_cols; c++) {
      cellsHTML += `<span class="cell" data-type="mlp-down-weight" data-row="${r}" data-col="${c}" data-val="${opacities[c].toFixed(3)}" style="background-color: rgba(255, 255, 255, ${opacities[c]}); border-radius: 0 !important; width: 4px; height: 6px; margin: 0;"></span>`;
    }
    downWeightHTML += `
      <tr style="height: 6px; border: none; padding: 0; margin: 0;">
        <td style="width: 25px; font-size: 7px; color: var(--text-secondary); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 6px;">in_${r}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  // DOWN-PROJECTION: 3. Bias b_down (C)
  let downBiasCellsHTML = '';
  for (let c = 0; c < C_in_cols; c++) {
    downBiasCellsHTML += `<span class="cell" data-type="mlp-down-bias" data-col="${c}" data-val="${biasValsDown[c].toFixed(3)}" style="background-color: rgba(255, 255, 255, ${biasValsDown[c]}); border-radius: 0 !important; width: 4px; height: 8px; margin: 0;"></span>`;
  }

  // DOWN-PROJECTION: 4. Output Y (B, T, C)
  let downOutputHTML = '';
  for (let t = 0; t < state.T; t++) {
    const opacities = getWeights(t + 7, C_in_cols);
    let cellsHTML = '';
    for (let c = 0; c < C_in_cols; c++) {
      cellsHTML += `<span class="cell" data-type="mlp-down-output" data-row="${t}" data-col="${c}" data-val="${opacities[c].toFixed(3)}" data-row-token="${tokenLabels[t]}" style="background-color: rgba(255, 255, 255, ${opacities[c]}); border-radius: 0 !important; width: 4px; height: 8px; margin: 0;"></span>`;
    }
    downOutputHTML += `
      <tr style="height: 8px; border: none; padding: 0; margin: 0;">
        <td style="width: 25px; font-size: 7px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px;">t_${t+1}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  return `
    <div class="embed-vis-container" style="gap: 8px; overflow-y: auto; max-height: 380px; padding-right: 4px;">
      <div class="vis-title">Feed Forward MLP Projection</div>
      
      <div style="display: flex; flex-direction: column; gap: 8px; width: 100%;">
        
        <!-- STEP I: UP-PROJECTION -->
        <div style="border: 1px dashed rgba(255,255,255,0.08); border-radius: 6px; padding: 6px; background: rgba(255,255,255,0.015);">
          <div style="font-size: 8.5px; font-weight: bold; color: #60a5fa; margin-bottom: 6px; text-transform: uppercase; font-family: var(--font-mono); text-align: center;">
            Step 1: Up-Projection (Expansion, C &rarr; 4C)
          </div>
          
          <div style="display: flex; flex-direction: column; gap: 6px;">
            <!-- Input -->
            <div class="tensor-section">
              <div class="vis-vector-label" style="text-align: left; font-size: 7.5px; font-weight: bold; color: var(--accent-color)">
                Input activations X (${state.B}, ${state.T}, C) &rarr; (${state.B}, ${state.T}, ${state.C})
              </div>
              <div class="vis-matrix-grid" style="padding: 4px;">
                <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                  <tbody>${upInputHTML}</tbody>
                </table>
              </div>
            </div>
            
            <div style="text-align: center; font-size: 8px; color: var(--text-muted); margin: -2px 0;">&times;</div>
            
            <!-- Weights -->
            <div class="tensor-section">
              <div class="vis-matrix-label" style="text-align: left; font-size: 7.5px; font-weight: bold; color: var(--accent-color)">
                Weights W_up (C, 4C) &rarr; (${state.C}, ${state.C * 4})
              </div>
              <div class="vis-matrix-grid" style="padding: 4px;">
                <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                  <tbody>${upWeightHTML}</tbody>
                </table>
              </div>
              <div class="vis-dots-note" style="font-size: 6px;">&bull;&bull;&bull; (${state.C - showRows} more rows)</div>
            </div>
            
            <div style="text-align: center; font-size: 8px; color: var(--text-muted); margin: -2px 0;">+</div>
            
            <!-- Bias -->
            <div class="tensor-section">
              <div class="vis-matrix-label" style="text-align: left; font-size: 7.5px; font-weight: bold; color: var(--accent-color)">
                Bias b_up (4C) &rarr; (${state.C * 4})
              </div>
              <div class="vis-matrix-grid" style="padding: 4px;">
                <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                  <tbody>
                    <tr style="height: 8px;">
                      <td style="width: 25px; font-size: 6.5px; color: var(--text-secondary); text-align: right; padding-right: 4px;">bias</td>
                      <td style="padding: 0;"><div style="display: flex;">${upBiasCellsHTML}</div></td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
            
            <div style="text-align: center; font-size: 8px; color: var(--text-muted); margin: -2px 0;">= (GELU)</div>
            
            <!-- Output X_up -->
            <div class="tensor-section">
              <div class="vis-output-label" style="text-align: left; font-size: 7.5px; font-weight: bold; color: #10b981">
                Expanded Activations X_up (${state.B}, ${state.T}, 4C) &rarr; (${state.B}, ${state.T}, ${state.C * 4})
              </div>
              <div class="vis-matrix-grid" style="padding: 4px;">
                <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                  <tbody>${upOutputHTML}</tbody>
                </table>
              </div>
            </div>
          </div>
        </div>

        <!-- STEP II: DOWN-PROJECTION -->
        <div style="border: 1px dashed rgba(255,255,255,0.08); border-radius: 6px; padding: 6px; background: rgba(255,255,255,0.015);">
          <div style="font-size: 8.5px; font-weight: bold; color: #a78bfa; margin-bottom: 6px; text-transform: uppercase; font-family: var(--font-mono); text-align: center;">
            Step 2: Down-Projection (Contraction, 4C &rarr; C)
          </div>
          
          <div style="display: flex; flex-direction: column; gap: 6px;">
            <!-- Input X_up -->
            <div class="tensor-section">
              <div class="vis-vector-label" style="text-align: left; font-size: 7.5px; font-weight: bold; color: var(--accent-color)">
                Input activations X_up (${state.B}, ${state.T}, 4C) &rarr; (${state.B}, ${state.T}, ${state.C * 4})
              </div>
              <div class="vis-matrix-grid" style="padding: 4px;">
                <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                  <tbody>${downInputHTML}</tbody>
                </table>
              </div>
            </div>
            
            <div style="text-align: center; font-size: 8px; color: var(--text-muted); margin: -2px 0;">&times;</div>
            
            <!-- Weights -->
            <div class="tensor-section">
              <div class="vis-matrix-label" style="text-align: left; font-size: 7.5px; font-weight: bold; color: var(--accent-color)">
                Weights W_down (4C, C) &rarr; (${state.C * 4}, ${state.C})
              </div>
              <div class="vis-matrix-grid" style="padding: 4px;">
                <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                  <tbody>${downWeightHTML}</tbody>
                </table>
              </div>
              <div class="vis-dots-note" style="font-size: 6px;">&bull;&bull;&bull; (${state.C * 4 - showRows} more rows)</div>
            </div>
            
            <div style="text-align: center; font-size: 8px; color: var(--text-muted); margin: -2px 0;">+</div>
            
            <!-- Bias -->
            <div class="tensor-section">
              <div class="vis-matrix-label" style="text-align: left; font-size: 7.5px; font-weight: bold; color: var(--accent-color)">
                Bias b_down (C) &rarr; (${state.C})
              </div>
              <div class="vis-matrix-grid" style="padding: 4px;">
                <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                  <tbody>
                    <tr style="height: 8px;">
                      <td style="width: 25px; font-size: 6.5px; color: var(--text-secondary); text-align: right; padding-right: 4px;">bias</td>
                      <td style="padding: 0;"><div style="display: flex;">${downBiasCellsHTML}</div></td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
            
            <div style="text-align: center; font-size: 8px; color: var(--text-muted); margin: -2px 0;">=</div>
            
            <!-- Output Y -->
            <div class="tensor-section">
              <div class="vis-output-label" style="text-align: left; font-size: 7.5px; font-weight: bold; color: #10b981">
                Output Y (${state.B}, ${state.T}, C) &rarr; (${state.B}, ${state.T}, ${state.C})
              </div>
              <div class="vis-matrix-grid" style="padding: 4px;">
                <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                  <tbody>${downOutputHTML}</tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
        
      </div>
    </div>
  `;
}

function generateSwiGLUProjHTML(state) {
  const tokenLabels = ["AI", "is", "a", "double", "edged"];
  const C_in_cols = 64;
  const H_cols = 170;
  const showRows = 6;

  function getWeights(rowIdx, count) {
    const weights = [];
    for (let i = 0; i < count; i++) {
      const val = Math.sin((i - rowIdx * 9) * 0.22) * Math.cos((i + rowIdx * 14) * 0.08);
      weights.push(0.02 + ((val + 1.0) / 2.0) * 0.96);
    }
    return weights;
  }

  const H_actual = Math.floor(8 * state.C / 3);

  // Generate grids
  // GATE (W1): Input X
  let xInputHTML = '';
  for (let t = 0; t < state.T; t++) {
    const opacities = getWeights(t, C_in_cols);
    let cellsHTML = '';
    for (let c = 0; c < C_in_cols; c++) {
      cellsHTML += `<span class="cell" style="background-color: rgba(255, 255, 255, ${opacities[c]}); border-radius: 0 !important; width: 3px; height: 6px; margin: 0;"></span>`;
    }
    xInputHTML += `
      <tr style="height: 6px; border: none; padding: 0; margin: 0;">
        <td style="width: 20px; font-size: 6px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 3px; border: none; background: transparent; line-height: 6px;">t${t+1}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  // GATE (W1): Weights W1 (C, H)
  let w1WeightHTML = '';
  for (let r = 0; r < showRows; r++) {
    const opacities = getWeights(r + 2, H_cols);
    let cellsHTML = '';
    for (let c = 0; c < H_cols; c++) {
      cellsHTML += `<span class="cell" style="background-color: rgba(255, 255, 255, ${opacities[c]}); border-radius: 0 !important; width: 1.2px; height: 5px; margin: 0;"></span>`;
    }
    w1WeightHTML += `
      <tr style="height: 5px; border: none; padding: 0; margin: 0;">
        <td style="width: 20px; font-size: 6px; color: var(--text-secondary); font-family: var(--font-mono); text-align: right; padding-right: 3px; border: none; background: transparent; line-height: 5px;">in_${r}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  // GATE (W1): Activated Output G = SiLU(X * W1)
  let gOutputHTML = '';
  for (let t = 0; t < state.T; t++) {
    const opacities = getWeights(t + 4, H_cols);
    let cellsHTML = '';
    for (let c = 0; c < H_cols; c++) {
      cellsHTML += `<span class="cell" style="background-color: rgba(96, 165, 250, ${opacities[c]}); border-radius: 0 !important; width: 1.2px; height: 6px; margin: 0;"></span>`;
    }
    gOutputHTML += `
      <tr style="height: 6px; border: none; padding: 0; margin: 0;">
        <td style="width: 20px; font-size: 6px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 3px; border: none; background: transparent; line-height: 6px;">t${t+1}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  // UP (W3): Weights W3 (C, H)
  let w3WeightHTML = '';
  for (let r = 0; r < showRows; r++) {
    const opacities = getWeights(r + 8, H_cols);
    let cellsHTML = '';
    for (let c = 0; c < H_cols; c++) {
      cellsHTML += `<span class="cell" style="background-color: rgba(255, 255, 255, ${opacities[c]}); border-radius: 0 !important; width: 1.2px; height: 5px; margin: 0;"></span>`;
    }
    w3WeightHTML += `
      <tr style="height: 5px; border: none; padding: 0; margin: 0;">
        <td style="width: 20px; font-size: 6px; color: var(--text-secondary); font-family: var(--font-mono); text-align: right; padding-right: 3px; border: none; background: transparent; line-height: 5px;">in_${r}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  // UP (W3): Output U = X * W3
  let uOutputHTML = '';
  for (let t = 0; t < state.T; t++) {
    const opacities = getWeights(t + 6, H_cols);
    let cellsHTML = '';
    for (let c = 0; c < H_cols; c++) {
      cellsHTML += `<span class="cell" style="background-color: rgba(52, 211, 153, ${opacities[c]}); border-radius: 0 !important; width: 1.2px; height: 6px; margin: 0;"></span>`;
    }
    uOutputHTML += `
      <tr style="height: 6px; border: none; padding: 0; margin: 0;">
        <td style="width: 20px; font-size: 6px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 3px; border: none; background: transparent; line-height: 6px;">t${t+1}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  // GATING: Element-wise Mult (G * U)
  let gatedHTML = '';
  for (let t = 0; t < state.T; t++) {
    const gOpacities = getWeights(t + 4, H_cols);
    const uOpacities = getWeights(t + 6, H_cols);
    let cellsHTML = '';
    for (let c = 0; c < H_cols; c++) {
      const prod = gOpacities[c] * uOpacities[c];
      cellsHTML += `<span class="cell" style="background-color: rgba(167, 139, 250, ${prod}); border-radius: 0 !important; width: 1.2px; height: 6px; margin: 0;"></span>`;
    }
    gatedHTML += `
      <tr style="height: 6px; border: none; padding: 0; margin: 0;">
        <td style="width: 20px; font-size: 6px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 3px; border: none; background: transparent; line-height: 6px;">t${t+1}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  // DOWN (W2): Weights W2 (H, C)
  let w2WeightHTML = '';
  for (let r = 0; r < showRows; r++) {
    const opacities = getWeights(r + 14, C_in_cols);
    let cellsHTML = '';
    for (let c = 0; c < C_in_cols; c++) {
      cellsHTML += `<span class="cell" style="background-color: rgba(255, 255, 255, ${opacities[c]}); border-radius: 0 !important; width: 3px; height: 5px; margin: 0;"></span>`;
    }
    w2WeightHTML += `
      <tr style="height: 5px; border: none; padding: 0; margin: 0;">
        <td style="width: 20px; font-size: 6px; color: var(--text-secondary); font-family: var(--font-mono); text-align: right; padding-right: 3px; border: none; background: transparent; line-height: 5px;">in_${r}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  // DOWN (W2): Final Output Y
  let finalOutputHTML = '';
  for (let t = 0; t < state.T; t++) {
    const opacities = getWeights(t + 10, C_in_cols);
    let cellsHTML = '';
    for (let c = 0; c < C_in_cols; c++) {
      cellsHTML += `<span class="cell" style="background-color: rgba(255, 255, 255, ${opacities[c]}); border-radius: 0 !important; width: 3px; height: 6px; margin: 0;"></span>`;
    }
    finalOutputHTML += `
      <tr style="height: 6px; border: none; padding: 0; margin: 0;">
        <td style="width: 20px; font-size: 6px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 3px; border: none; background: transparent; line-height: 6px;">t${t+1}</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
      </tr>
    `;
  }

  return `
    <div class="embed-vis-container" style="gap: 8px; overflow-y: auto; max-height: 480px; padding-right: 4px;">
      <div class="vis-title">SwiGLU MLP Block Visualizer</div>
      
      <div style="display: flex; flex-direction: column; gap: 8px; width: 100%;">
        
        <!-- STEP I: Parallel Projections (W1 & W3) -->
        <div style="border: 1px dashed rgba(255,255,255,0.08); border-radius: 6px; padding: 6px; background: rgba(255,255,255,0.015);">
          <div style="font-size: 8.5px; font-weight: bold; color: #60a5fa; margin-bottom: 6px; text-transform: uppercase; font-family: var(--font-mono); text-align: center;">
            Step 1: Parallel Projection & Gating
          </div>
          
          <div style="display: flex; gap: 8px; width: 100%;">
            <!-- Gate Branch (W1) -->
            <div style="flex: 1; display: flex; flex-direction: column; gap: 4px;">
              <div style="font-size: 7px; font-weight: bold; color: #60a5fa; text-align: center; text-transform: uppercase;">
                Branch A: Gate &amp; SiLU
              </div>
              
              <div class="tensor-section">
                <div class="vis-vector-label" style="text-align: left; font-size: 7px; color: var(--text-muted)">
                  Input X (${state.B}, ${state.T}, C)
                </div>
                <div class="vis-matrix-grid" style="padding: 3px;">
                  <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                    <tbody>${xInputHTML}</tbody>
                  </table>
                </div>
              </div>
              
              <div style="text-align: center; font-size: 8px; color: var(--text-muted);">&times;</div>
              
              <div class="tensor-section">
                <div class="vis-matrix-label" style="text-align: left; font-size: 7px; color: var(--text-muted)">
                  Gate Weights W1 (C, H) &rarr; (${state.C}, ${H_actual})
                </div>
                <div class="vis-matrix-grid" style="padding: 3px;">
                  <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                    <tbody>${w1WeightHTML}</tbody>
                  </table>
                </div>
              </div>
              
              <div style="text-align: center; font-size: 8px; color: var(--text-muted);">= SiLU</div>
              
              <div class="tensor-section">
                <div class="vis-output-label" style="text-align: left; font-size: 7px; color: #60a5fa">
                  Gate Activations G (${state.B}, ${state.T}, H)
                </div>
                <div class="vis-matrix-grid" style="padding: 3px;">
                  <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                    <tbody>${gOutputHTML}</tbody>
                  </table>
                </div>
              </div>
            </div>

            <!-- Up Branch (W3) -->
            <div style="flex: 1; display: flex; flex-direction: column; gap: 4px;">
              <div style="font-size: 7px; font-weight: bold; color: #34d399; text-align: center; text-transform: uppercase;">
                Branch B: Up-Projection
              </div>
              
              <div class="tensor-section">
                <div class="vis-vector-label" style="text-align: left; font-size: 7px; color: var(--text-muted)">
                  Input X (${state.B}, ${state.T}, C)
                </div>
                <div class="vis-matrix-grid" style="padding: 3px;">
                  <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                    <tbody>${xInputHTML}</tbody>
                  </table>
                </div>
              </div>
              
              <div style="text-align: center; font-size: 8px; color: var(--text-muted);">&times;</div>
              
              <div class="tensor-section">
                <div class="vis-matrix-label" style="text-align: left; font-size: 7px; color: var(--text-muted)">
                  Up Weights W3 (C, H) &rarr; (${state.C}, ${H_actual})
                </div>
                <div class="vis-matrix-grid" style="padding: 3px;">
                  <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                    <tbody>${w3WeightHTML}</tbody>
                  </table>
                </div>
              </div>
              
              <div style="text-align: center; font-size: 8px; color: var(--text-muted);">=</div>
              
              <div class="tensor-section">
                <div class="vis-output-label" style="text-align: left; font-size: 7px; color: #34d399">
                  Up Activations U (${state.B}, ${state.T}, H)
                </div>
                <div class="vis-matrix-grid" style="padding: 3px;">
                  <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                    <tbody>${uOutputHTML}</tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        </div>

        <!-- STEP II: Hadamard Product Gating -->
        <div style="border: 1px dashed rgba(255,255,255,0.08); border-radius: 6px; padding: 6px; background: rgba(255,255,255,0.015);">
          <div style="font-size: 8.5px; font-weight: bold; color: #a78bfa; margin-bottom: 6px; text-transform: uppercase; font-family: var(--font-mono); text-align: center;">
            Step 2: Element-wise Gating (Gate &otimes; Up)
          </div>
          
          <div class="tensor-section">
            <div class="vis-vector-label" style="text-align: left; font-size: 7px; color: var(--text-muted)">
              Hadamard Product of activated Gate and Up branches &rarr; (${state.B}, ${state.T}, ${H_actual})
            </div>
            <div class="vis-matrix-grid" style="padding: 4px;">
              <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                <tbody>${gatedHTML}</tbody>
              </table>
            </div>
          </div>
        </div>

        <!-- STEP III: DOWN-PROJECTION -->
        <div style="border: 1px dashed rgba(255,255,255,0.08); border-radius: 6px; padding: 6px; background: rgba(255,255,255,0.015);">
          <div style="font-size: 8.5px; font-weight: bold; color: #f43f5e; margin-bottom: 6px; text-transform: uppercase; font-family: var(--font-mono); text-align: center;">
            Step 3: Down-Projection (Contraction, H &rarr; C)
          </div>
          
          <div style="display: flex; flex-direction: column; gap: 6px;">
            <!-- Gated input -->
            <div class="tensor-section">
              <div class="vis-vector-label" style="text-align: left; font-size: 7.5px; color: var(--text-muted)">
                Gated intermediate (${state.B}, ${state.T}, H) &rarr; (${state.B}, ${state.T}, ${H_actual})
              </div>
              <div class="vis-matrix-grid" style="padding: 4px;">
                <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                  <tbody>${gatedHTML}</tbody>
                </table>
              </div>
            </div>
            
            <div style="text-align: center; font-size: 8px; color: var(--text-muted); margin: -2px 0;">&times;</div>
            
            <!-- Weights -->
            <div class="tensor-section">
              <div class="vis-matrix-label" style="text-align: left; font-size: 7.5px; color: var(--text-muted)">
                Down weights W2 (H, C) &rarr; (${H_actual}, ${state.C})
              </div>
              <div class="vis-matrix-grid" style="padding: 4px;">
                <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                  <tbody>${w2WeightHTML}</tbody>
                </table>
              </div>
              <div class="vis-dots-note" style="font-size: 6px;">&bull;&bull;&bull; (${H_actual - showRows} more rows)</div>
            </div>
            
            <div style="text-align: center; font-size: 8px; color: var(--text-muted); margin: -2px 0;">=</div>
            
            <!-- Output Y -->
            <div class="tensor-section">
              <div class="vis-output-label" style="text-align: left; font-size: 7.5px; font-weight: bold; color: #10b981">
                Final MLP output Y (${state.B}, ${state.T}, C) &rarr; (${state.B}, ${state.T}, ${state.C})
              </div>
              <div class="vis-matrix-grid" style="padding: 4px;">
                <table style="border-collapse: collapse; width: 100%; border: none; background: transparent; table-layout: fixed;">
                  <tbody>${finalOutputHTML}</tbody>
                </table>
              </div>
            </div>
          </div>
        </div>

      </div>
    </div>
  `;
}

// 3. Self-Attention Causal Math Visualizer
function generateAttentionVisHTML(nodeKey, state) {
  const tokenLabels = ["AI", "is", "a", "double", "edged"];

  // Helper to generate deterministic wave values
  function getVals(rowIdx, count, scale = 1.0) {
    const vals = [];
    for (let i = 0; i < count; i++) {
      const base = Math.sin((i + rowIdx * 17) * 0.15) * 1.4 + Math.cos((i - rowIdx * 9) * 0.3) * 0.7;
      vals.push(0.02 + ((base + 2.0) / 4.0) * 0.96 * scale);
    }
    return vals;
  }

  if (nodeKey === 'attn_matmul_bottom') {
    // Generate Query Q heatmap (5 x 8)
    let qHTML = '';
    for (let r = 0; r < 5; r++) {
      const ops = getVals(r, 8);
      let cells = '';
      for (let c = 0; c < 8; c++) {
        cells += `<span class="cell" data-type="matmul-q" data-row="${r}" data-col="${c}" data-val="${ops[c].toFixed(3)}" data-row-token="${tokenLabels[r]}" style="background-color: rgba(96, 165, 250, ${ops[c]}); width: 6px; height: 6px; border-radius: 0; border: 0.2px solid rgba(255,255,255,0.05);"></span>`;
      }
      qHTML += `
        <div style="display: flex; align-items: center; height: 6px; margin-bottom: 1px;">
          <span style="width: 20px; font-size: 5.5px; color: var(--text-muted); text-align: right; margin-right: 3px; font-family: var(--font-mono); white-space: nowrap; overflow: hidden;">"${tokenLabels[r]}"</span>
          <div style="display: flex; gap: 0;">${cells}</div>
        </div>
      `;
    }

    // Generate Key Transposed K^T heatmap (8 x 5)
    let ktHTML = '';
    for (let r = 0; r < 8; r++) {
      const ops = getVals(r + 10, 5);
      let cells = '';
      for (let c = 0; c < 5; c++) {
        cells += `<span class="cell" data-type="matmul-kt" data-row="${r}" data-col="${c}" data-val="${ops[c].toFixed(3)}" data-col-token="${tokenLabels[c]}" style="background-color: rgba(52, 211, 153, ${ops[c]}); width: 6px; height: 6px; border-radius: 0; border: 0.2px solid rgba(255,255,255,0.05);"></span>`;
      }
      ktHTML += `
        <div style="display: flex; align-items: center; height: 6px; margin-bottom: 1px;">
          <span style="width: 20px; font-size: 5px; color: var(--text-muted); text-align: right; margin-right: 3px; font-family: var(--font-mono);">ch_${r+1}</span>
          <div style="display: flex; gap: 0;">${cells}</div>
        </div>
      `;
    }

    // Generate Output Scores heatmap (5 x 5)
    let outHTML = '';
    for (let r = 0; r < 5; r++) {
      const ops = getVals(r * 2 + 5, 5);
      let cells = '';
      for (let c = 0; c < 5; c++) {
        cells += `<span class="cell" data-type="matmul-scores" data-row="${r}" data-col="${c}" data-val="${ops[c].toFixed(3)}" data-row-token="${tokenLabels[r]}" data-col-token="${tokenLabels[c]}" style="background-color: rgba(167, 139, 250, ${ops[c]}); width: 6px; height: 6px; border-radius: 0; border: 0.2px solid rgba(255,255,255,0.05);"></span>`;
      }
      outHTML += `
        <div style="display: flex; align-items: center; height: 6px; margin-bottom: 1px;">
          <span style="width: 20px; font-size: 5.5px; color: var(--text-muted); text-align: right; margin-right: 3px; font-family: var(--font-mono); white-space: nowrap; overflow: hidden;">"${tokenLabels[r]}"</span>
          <div style="display: flex; gap: 0;">${cells}</div>
        </div>
      `;
    }

    return `
      <div class="embed-vis-container" style="gap: 8px;">
        <div class="vis-title">Attention Score Matrix Product (Q &times; K^T)</div>
        <div class="vis-subtitle" style="font-size: 7.5px; color: var(--text-secondary); margin-bottom: 2px;">
          Query $Q$ is multiplied by Key Transposed $K^T$ to compute similarity scores between all token positions, yielding a $5 \times 5$ score matrix.
        </div>
        
        <div style="display: flex; align-items: center; justify-content: space-between; width: 100%; gap: 4px; background: rgba(15, 23, 42, 0.4); padding: 8px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.06);">
          <!-- Query Q -->
          <div style="display: flex; flex-direction: column; align-items: center;">
            <div style="font-size: 7px; font-weight: bold; color: #60a5fa; margin-bottom: 4px; text-transform: uppercase; font-family: var(--font-mono);">Q (5 &times; 64)</div>
            <div style="display: flex; flex-direction: column;">${qHTML}</div>
          </div>
          
          <div style="font-size: 11px; font-weight: bold; color: var(--text-muted);">&times;</div>
          
          <!-- Key K^T -->
          <div style="display: flex; flex-direction: column; align-items: center;">
            <div style="font-size: 7px; font-weight: bold; color: #34d399; margin-bottom: 4px; text-transform: uppercase; font-family: var(--font-mono);">K^T (64 &times; 5)</div>
            <div style="display: flex; margin-left: 23px; font-family: var(--font-mono); font-size: 5px; text-align: center; color: var(--text-muted); width: 30px; margin-bottom: 1.5px; gap: 0;">
              <span style="flex: 1;">"AI"</span>
              <span style="flex: 1;">"is"</span>
              <span style="flex: 1;">"a"</span>
              <span style="flex: 1;">"db"</span>
              <span style="flex: 1;">"ed"</span>
            </div>
            <div style="display: flex; flex-direction: column;">${ktHTML}</div>
          </div>
          
          <div style="font-size: 11px; font-weight: bold; color: var(--text-muted);">=</div>
          
          <!-- Scores -->
          <div style="display: flex; flex-direction: column; align-items: center;">
            <div style="font-size: 7px; font-weight: bold; color: #a78bfa; margin-bottom: 4px; text-transform: uppercase; font-family: var(--font-mono);">Scores (5 &times; 5)</div>
            <div style="display: flex; margin-left: 23px; font-family: var(--font-mono); font-size: 5px; text-align: center; color: var(--text-muted); width: 30px; margin-bottom: 1.5px; gap: 0;">
              <span style="flex: 1;">"AI"</span>
              <span style="flex: 1;">"is"</span>
              <span style="flex: 1;">"a"</span>
              <span style="flex: 1;">"db"</span>
              <span style="flex: 1;">"ed"</span>
            </div>
            <div style="display: flex; flex-direction: column;">${outHTML}</div>
          </div>
        </div>
      </div>
    `;
  }

  if (nodeKey === 'attn_scale') {
    const d_k = Math.floor(state.C / state.h);
    const scaleFactor = (1.0 / Math.sqrt(d_k)).toFixed(3);
    const scaleFactorNum = 1.0 / Math.sqrt(d_k);

    // Input raw scores heatmap (5 x 5, full scale = 1.0)
    let inputHTML = '';
    for (let r = 0; r < 5; r++) {
      const ops = getVals(r * 2 + 5, 5, 1.0);
      let cells = '';
      for (let c = 0; c < 5; c++) {
        cells += `<span class="cell" data-type="scale-raw" data-row="${r}" data-col="${c}" data-val="${ops[c].toFixed(3)}" data-row-token="${tokenLabels[r]}" data-col-token="${tokenLabels[c]}" style="background-color: rgba(167, 139, 250, ${ops[c]}); width: 6px; height: 6px; border-radius: 0; border: 0.2px solid rgba(255,255,255,0.05);"></span>`;
      }
      inputHTML += `
        <div style="display: flex; align-items: center; height: 6px; margin-bottom: 1px;">
          <span style="width: 20px; font-size: 5.5px; color: var(--text-muted); text-align: right; margin-right: 3px; font-family: var(--font-mono); white-space: nowrap; overflow: hidden;">"${tokenLabels[r]}"</span>
          <div style="display: flex; gap: 0;">${cells}</div>
        </div>
      `;
    }

    // Output scaled scores heatmap (5 x 5, scaled down to 0.35 visually to indicate division)
    let outputHTML = '';
    for (let r = 0; r < 5; r++) {
      const opsRaw = getVals(r * 2 + 5, 5, 1.0);
      let cells = '';
      for (let c = 0; c < 5; c++) {
        const visualOpacity = opsRaw[c] * 0.35;
        cells += `<span class="cell" data-type="scale-scaled" data-row="${r}" data-col="${c}" data-val="${(opsRaw[c] * scaleFactorNum).toFixed(3)}" data-row-token="${tokenLabels[r]}" data-col-token="${tokenLabels[c]}" style="background-color: rgba(167, 139, 250, ${visualOpacity}); width: 6px; height: 6px; border-radius: 0; border: 0.2px solid rgba(255,255,255,0.05);"></span>`;
      }
      outputHTML += `
        <div style="display: flex; align-items: center; height: 6px; margin-bottom: 1px;">
          <span style="width: 20px; font-size: 5.5px; color: var(--text-muted); text-align: right; margin-right: 3px; font-family: var(--font-mono); white-space: nowrap; overflow: hidden;">"${tokenLabels[r]}"</span>
          <div style="display: flex; gap: 0;">${cells}</div>
        </div>
      `;
    }

    return `
      <div class="embed-vis-container" style="gap: 8px;">
        <div class="vis-title">Attention Score Scaling (1 / &radic;d_k)</div>
        <div class="vis-subtitle" style="font-size: 7.5px; color: var(--text-secondary); margin-bottom: 2px;">
          Divides scores by the square root of the head dimension ($d_k$) to stabilize gradients during softmax training.
        </div>

        <div style="display: flex; flex-direction: column; gap: 4px; padding: 6px; background: rgba(15,23,42,0.5); border: 0.8px solid rgba(255,255,255,0.08); border-radius: 4px; font-family: var(--font-mono); font-size: 7.5px; color: var(--text-secondary); width: 100%;">
          <div style="display: flex; justify-content: space-between;">
            <span>Head Dimension (d_k):</span>
            <span style="color: #60a5fa; font-weight: bold;">C / h = ${state.C} / ${state.h} = ${d_k}</span>
          </div>
          <div style="display: flex; justify-content: space-between;">
            <span>Scale factor (1 / &radic;d_k):</span>
            <span style="color: #34d399; font-weight: bold;">1 / &radic;${d_k} = 1 / 8 = ${scaleFactor}</span>
          </div>
        </div>
        
        <div style="display: flex; align-items: center; justify-content: space-between; width: 100%; gap: 4px; background: rgba(15, 23, 42, 0.4); padding: 8px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.06);">
          <!-- Raw Input -->
          <div style="display: flex; flex-direction: column; align-items: center;">
            <div style="font-size: 7px; font-weight: bold; color: var(--text-muted); margin-bottom: 4px; text-transform: uppercase; font-family: var(--font-mono);">Raw Scores (5 &times; 5)</div>
            <div style="display: flex; margin-left: 23px; font-family: var(--font-mono); font-size: 5px; text-align: center; color: var(--text-muted); width: 30px; margin-bottom: 1.5px; gap: 0;">
              <span style="flex: 1;">"AI"</span>
              <span style="flex: 1;">"is"</span>
              <span style="flex: 1;">"a"</span>
              <span style="flex: 1;">"db"</span>
              <span style="flex: 1;">"ed"</span>
            </div>
            <div style="display: flex; flex-direction: column;">${inputHTML}</div>
          </div>
          
          <div style="display: flex; flex-direction: column; align-items: center; gap: 1px; text-align: center; max-width: 60px;">
            <div style="font-size: 11px; font-weight: bold; color: var(--accent-color);">&times; ${scaleFactor}</div>
            <div style="font-size: 5.5px; color: var(--text-muted); line-height: 1.1;">(Scale down)</div>
          </div>
          
          <!-- Scaled Output -->
          <div style="display: flex; flex-direction: column; align-items: center;">
            <div style="font-size: 7px; font-weight: bold; color: #a78bfa; margin-bottom: 4px; text-transform: uppercase; font-family: var(--font-mono);">Scaled (5 &times; 5)</div>
            <div style="display: flex; margin-left: 23px; font-family: var(--font-mono); font-size: 5px; text-align: center; color: var(--text-muted); width: 30px; margin-bottom: 1.5px; gap: 0;">
              <span style="flex: 1;">"AI"</span>
              <span style="flex: 1;">"is"</span>
              <span style="flex: 1;">"a"</span>
              <span style="flex: 1;">"db"</span>
              <span style="flex: 1;">"ed"</span>
            </div>
            <div style="display: flex; flex-direction: column;">${outputHTML}</div>
          </div>
        </div>
      </div>
    `;
  }

  if (nodeKey === 'attn_mask') {
    // Input scaled scores heatmap (5 x 5, all positions visible)
    let inputHTML = '';
    for (let r = 0; r < 5; r++) {
      const ops = getVals(r * 2 + 5, 5, 0.35);
      let cells = '';
      for (let c = 0; c < 5; c++) {
        cells += `<span class="cell" data-type="mask-input" data-row="${r}" data-col="${c}" data-val="${ops[c].toFixed(3)}" data-row-token="${tokenLabels[r]}" data-col-token="${tokenLabels[c]}" style="background-color: rgba(167, 139, 250, ${ops[c]}); width: 6px; height: 6px; border-radius: 0; border: 0.2px solid rgba(255,255,255,0.05);"></span>`;
      }
      inputHTML += `
        <div style="display: flex; align-items: center; height: 6px; margin-bottom: 1px;">
          <span style="width: 20px; font-size: 5.5px; color: var(--text-muted); text-align: right; margin-right: 3px; font-family: var(--font-mono); white-space: nowrap; overflow: hidden;">"${tokenLabels[r]}"</span>
          <div style="display: flex; gap: 0;">${cells}</div>
        </div>
      `;
    }

    // Causal mask matrix (5 x 5)
    let maskHTML = '';
    for (let r = 0; r < 5; r++) {
      let cells = '';
      for (let c = 0; c < 5; c++) {
        if (c <= r) {
          cells += `<span class="cell" data-type="mask-filter" data-row="${r}" data-col="${c}" data-val="0" data-row-token="${tokenLabels[r]}" data-col-token="${tokenLabels[c]}" style="background-color: rgba(255, 255, 255, 0.05); width: 6px; height: 6px; border-radius: 0; border: 0.2px solid rgba(255,255,255,0.05); display: flex; align-items: center; justify-content: center; font-size: 4px; color: rgba(255,255,255,0.25);">0</span>`;
        } else {
          cells += `<span class="cell" data-type="mask-filter" data-row="${r}" data-col="${c}" data-val="-Infinity" data-row-token="${tokenLabels[r]}" data-col-token="${tokenLabels[c]}" style="background-color: rgba(239, 68, 68, 0.85); width: 6px; height: 6px; border-radius: 0; border: 0.2px solid rgba(255,255,255,0.05); display: flex; align-items: center; justify-content: center; font-size: 3.5px; color: white; font-weight: bold;">-&infin;</span>`;
        }
      }
      maskHTML += `
        <div style="display: flex; align-items: center; height: 6px; margin-bottom: 1px;">
          <span style="width: 20px; font-size: 5.5px; color: var(--text-muted); text-align: right; margin-right: 3px; font-family: var(--font-mono); white-space: nowrap; overflow: hidden;">"${tokenLabels[r]}"</span>
          <div style="display: flex; gap: 0;">${cells}</div>
        </div>
      `;
    }

    // Output masked scores (5 x 5, causal upper triangle masked to zero opacity)
    let outputHTML = '';
    for (let r = 0; r < 5; r++) {
      const ops = getVals(r * 2 + 5, 5, 0.35);
      let cells = '';
      for (let c = 0; c < 5; c++) {
        if (c <= r) {
          cells += `<span class="cell" data-type="mask-output" data-row="${r}" data-col="${c}" data-val="${ops[c].toFixed(3)}" data-row-token="${tokenLabels[r]}" data-col-token="${tokenLabels[c]}" style="background-color: rgba(167, 139, 250, ${ops[c]}); width: 6px; height: 6px; border-radius: 0; border: 0.2px solid rgba(255,255,255,0.05);"></span>`;
        } else {
          cells += `<span class="cell" data-type="mask-output" data-row="${r}" data-col="${c}" data-val="-Infinity" data-row-token="${tokenLabels[r]}" data-col-token="${tokenLabels[c]}" style="background-color: rgba(255,255,255,0.015); width: 6px; height: 6px; border-radius: 0; border: 0.5px dotted rgba(239,68,68,0.25);"></span>`;
        }
      }
      outputHTML += `
        <div style="display: flex; align-items: center; height: 6px; margin-bottom: 1px;">
          <span style="width: 20px; font-size: 5.5px; color: var(--text-muted); text-align: right; margin-right: 3px; font-family: var(--font-mono); white-space: nowrap; overflow: hidden;">"${tokenLabels[r]}"</span>
          <div style="display: flex; gap: 0;">${cells}</div>
        </div>
      `;
    }

    return `
      <div class="embed-vis-container" style="gap: 8px;">
        <div class="vis-title">Causal Attention Masking (+ Causal Mask)</div>
        <div class="vis-subtitle" style="font-size: 7.5px; color: var(--text-secondary); margin-bottom: 2px;">
          An element-wise addition of the Causal Mask matrix is performed. Upper-triangle values (future tokens) are set to $-\\infty$, so their softmax probability becomes $0$.
        </div>
        
        <div style="display: flex; align-items: center; justify-content: space-between; width: 100%; gap: 4px; background: rgba(15, 23, 42, 0.4); padding: 8px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.06);">
          <!-- Input Scaled Scores -->
          <div style="display: flex; flex-direction: column; align-items: center;">
            <div style="font-size: 7px; font-weight: bold; color: var(--text-muted); margin-bottom: 4px; text-transform: uppercase; font-family: var(--font-mono);">Scaled Scores</div>
            <div style="display: flex; margin-left: 23px; font-family: var(--font-mono); font-size: 5px; text-align: center; color: var(--text-muted); width: 30px; margin-bottom: 1.5px; gap: 0;">
              <span style="flex: 1;">"AI"</span>
              <span style="flex: 1;">"is"</span>
              <span style="flex: 1;">"a"</span>
              <span style="flex: 1;">"db"</span>
              <span style="flex: 1;">"ed"</span>
            </div>
            <div style="display: flex; flex-direction: column;">${inputHTML}</div>
          </div>
          
          <div style="font-size: 11px; font-weight: bold; color: var(--text-muted);">+</div>
          
          <!-- Causal Mask -->
          <div style="display: flex; flex-direction: column; align-items: center;">
            <div style="font-size: 7px; font-weight: bold; color: #ef4444; margin-bottom: 4px; text-transform: uppercase; font-family: var(--font-mono);">Causal Mask</div>
            <div style="display: flex; margin-left: 23px; font-family: var(--font-mono); font-size: 5px; text-align: center; color: var(--text-muted); width: 30px; margin-bottom: 1.5px; gap: 0;">
              <span style="flex: 1;">"AI"</span>
              <span style="flex: 1;">"is"</span>
              <span style="flex: 1;">"a"</span>
              <span style="flex: 1;">"db"</span>
              <span style="flex: 1;">"ed"</span>
            </div>
            <div style="display: flex; flex-direction: column;">${maskHTML}</div>
          </div>
          
          <div style="font-size: 11px; font-weight: bold; color: var(--text-muted);">=</div>
          
          <!-- Masked Scores -->
          <div style="display: flex; flex-direction: column; align-items: center;">
            <div style="font-size: 7px; font-weight: bold; color: #a78bfa; margin-bottom: 4px; text-transform: uppercase; font-family: var(--font-mono);">Masked Scores</div>
            <div style="display: flex; margin-left: 23px; font-family: var(--font-mono); font-size: 5px; text-align: center; color: var(--text-muted); width: 30px; margin-bottom: 1.5px; gap: 0;">
              <span style="flex: 1;">"AI"</span>
              <span style="flex: 1;">"is"</span>
              <span style="flex: 1;">"a"</span>
              <span style="flex: 1;">"db"</span>
              <span style="flex: 1;">"ed"</span>
            </div>
            <div style="display: flex; flex-direction: column;">${outputHTML}</div>
          </div>
        </div>
      </div>
    `;
  }

  if (nodeKey === 'attn_softmax') {
    // Input masked scores heatmap (5 x 5)
    let inputHTML = '';
    for (let r = 0; r < 5; r++) {
      const ops = getVals(r * 2 + 5, 5, 0.35);
      let cells = '';
      for (let c = 0; c < 5; c++) {
        if (c <= r) {
          cells += `<span class="cell" data-type="softmax-input" data-row="${r}" data-col="${c}" data-val="${ops[c].toFixed(3)}" data-row-token="${tokenLabels[r]}" data-col-token="${tokenLabels[c]}" style="background-color: rgba(167, 139, 250, ${ops[c]}); width: 6px; height: 6px; border-radius: 0; border: 0.2px solid rgba(255,255,255,0.05);"></span>`;
        } else {
          cells += `<span class="cell" data-type="softmax-input" data-row="${r}" data-col="${c}" data-val="-Infinity" data-row-token="${tokenLabels[r]}" data-col-token="${tokenLabels[c]}" style="background-color: rgba(255,255,255,0.015); width: 6px; height: 6px; border-radius: 0; border: 0.5px dotted rgba(255,255,255,0.1);"></span>`;
        }
      }
      inputHTML += `
        <div style="display: flex; align-items: center; height: 6px; margin-bottom: 1px;">
          <span style="width: 20px; font-size: 5.5px; color: var(--text-muted); text-align: right; margin-right: 3px; font-family: var(--font-mono); white-space: nowrap; overflow: hidden;">"${tokenLabels[r]}"</span>
          <div style="display: flex; gap: 0;">${cells}</div>
        </div>
      `;
    }

    // Output softmax probabilities heatmap (5 x 5, row-wise normalized to sum to 1.0)
    const probs = [
      [1.0, 0, 0, 0, 0],
      [0.7, 0.3, 0, 0, 0],
      [0.15, 0.55, 0.3, 0, 0],
      [0.2, 0.1, 0.3, 0.4, 0],
      [0.05, 0.15, 0.2, 0.1, 0.5]
    ];

    let outputHTML = '';
    for (let r = 0; r < 5; r++) {
      let cells = '';
      for (let c = 0; c < 5; c++) {
        const p = probs[r][c];
        if (p > 0) {
          cells += `<span class="cell" data-type="softmax-output" data-row="${r}" data-col="${c}" data-val="${p.toFixed(3)}" data-row-token="${tokenLabels[r]}" data-col-token="${tokenLabels[c]}" style="background-color: rgba(167, 139, 250, ${p}); width: 6px; height: 6px; border-radius: 0; border: 0.2px solid rgba(255,255,255,0.05);"></span>`;
        } else {
          cells += `<span class="cell" data-type="softmax-output" data-row="${r}" data-col="${c}" data-val="0.000" data-row-token="${tokenLabels[r]}" data-col-token="${tokenLabels[c]}" style="background-color: rgba(255, 255, 255, 0.015); width: 6px; height: 6px; border-radius: 0; border: 0.5px dotted rgba(255,255,255,0.1);"></span>`;
        }
      }
      outputHTML += `
        <div style="display: flex; align-items: center; height: 6px; margin-bottom: 1px;">
          <span style="width: 20px; font-size: 5.5px; color: var(--text-muted); text-align: right; margin-right: 3px; font-family: var(--font-mono); white-space: nowrap; overflow: hidden;">"${tokenLabels[r]}"</span>
          <div style="display: flex; gap: 0;">${cells}</div>
        </div>
      `;
    }

    return `
      <div class="embed-vis-container" style="gap: 8px;">
        <div class="vis-title">Attention Softmax (Row-wise Probability)</div>
        <div class="vis-subtitle" style="font-size: 7.5px; color: var(--text-secondary); margin-bottom: 2px;">
          Applies the softmax function along each row. The values exponentiate and normalize, so each row sums to $1.0$ and represents a valid probability distribution.
        </div>
        
        <div style="display: flex; align-items: center; justify-content: space-between; width: 100%; gap: 4px; background: rgba(15, 23, 42, 0.4); padding: 8px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.06);">
          <!-- Input Masked Scores -->
          <div style="display: flex; flex-direction: column; align-items: center;">
            <div style="font-size: 7px; font-weight: bold; color: var(--text-muted); margin-bottom: 4px; text-transform: uppercase; font-family: var(--font-mono);">Masked Scores</div>
            <div style="display: flex; margin-left: 23px; font-family: var(--font-mono); font-size: 5px; text-align: center; color: var(--text-muted); width: 30px; margin-bottom: 1.5px; gap: 0;">
              <span style="flex: 1;">"AI"</span>
              <span style="flex: 1;">"is"</span>
              <span style="flex: 1;">"a"</span>
              <span style="flex: 1;">"db"</span>
              <span style="flex: 1;">"ed"</span>
            </div>
            <div style="display: flex; flex-direction: column;">${inputHTML}</div>
          </div>
          
          <!-- Operator symbol -->
          <div style="display: flex; flex-direction: column; align-items: center; gap: 1px; text-align: center; max-width: 60px;">
            <div style="font-size: 8px; font-weight: bold; color: var(--accent-color); font-family: var(--font-mono);">Softmax</div>
            <div style="font-size: 5px; color: var(--text-muted); line-height: 1.1; font-style: italic;">e^x / &Sigma; e^x<br>(Row-wise)</div>
          </div>
          
          <!-- Output Probabilities -->
          <div style="display: flex; flex-direction: column; align-items: center;">
            <div style="font-size: 7px; font-weight: bold; color: #a78bfa; margin-bottom: 4px; text-transform: uppercase; font-family: var(--font-mono);">Probabilities</div>
            <div style="display: flex; margin-left: 23px; font-family: var(--font-mono); font-size: 5px; text-align: center; color: var(--text-muted); width: 30px; margin-bottom: 1.5px; gap: 0;">
              <span style="flex: 1;">"AI"</span>
              <span style="flex: 1;">"is"</span>
              <span style="flex: 1;">"a"</span>
              <span style="flex: 1;">"db"</span>
              <span style="flex: 1;">"ed"</span>
            </div>
            <div style="display: flex; flex-direction: column;">${outputHTML}</div>
          </div>
        </div>
      </div>
    `;
  }

  if (nodeKey === 'attn_matmul_top') {
    // Softmax probabilities A (5 x 5)
    const probs = [
      [1.0, 0, 0, 0, 0],
      [0.7, 0.3, 0, 0, 0],
      [0.15, 0.55, 0.3, 0, 0],
      [0.2, 0.1, 0.3, 0.4, 0],
      [0.05, 0.15, 0.2, 0.1, 0.5]
    ];

    let aHTML = '';
    for (let r = 0; r < 5; r++) {
      let cells = '';
      for (let c = 0; c < 5; c++) {
        const p = probs[r][c];
        if (p > 0) {
          cells += `<span class="cell" data-type="matmul-top-a" data-row="${r}" data-col="${c}" data-val="${p.toFixed(3)}" data-row-token="${tokenLabels[r]}" data-col-token="${tokenLabels[c]}" style="background-color: rgba(167, 139, 250, ${p}); width: 6px; height: 6px; border-radius: 0; border: 0.2px solid rgba(255,255,255,0.05);"></span>`;
        } else {
          cells += `<span class="cell" data-type="matmul-top-a" data-row="${r}" data-col="${c}" data-val="0.000" data-row-token="${tokenLabels[r]}" data-col-token="${tokenLabels[c]}" style="background-color: rgba(255,255,255,0.015); width: 6px; height: 6px; border-radius: 0; border: 0.5px dotted rgba(255,255,255,0.1);"></span>`;
        }
      }
      aHTML += `
        <div style="display: flex; align-items: center; height: 6px; margin-bottom: 1px;">
          <span style="width: 20px; font-size: 5.5px; color: var(--text-muted); text-align: right; margin-right: 3px; font-family: var(--font-mono); white-space: nowrap; overflow: hidden;">"${tokenLabels[r]}"</span>
          <div style="display: flex; gap: 0;">${cells}</div>
        </div>
      `;
    }

    // Values V (5 x 8)
    let vHTML = '';
    for (let r = 0; r < 5; r++) {
      const ops = getVals(r + 15, 8);
      let cells = '';
      for (let c = 0; c < 8; c++) {
        cells += `<span class="cell" data-type="matmul-top-v" data-row="${r}" data-col="${c}" data-val="${ops[c].toFixed(3)}" data-row-token="${tokenLabels[r]}" style="background-color: rgba(139, 92, 246, ${ops[c]}); width: 6px; height: 6px; border-radius: 0; border: 0.2px solid rgba(255,255,255,0.05);"></span>`;
      }
      vHTML += `
        <div style="display: flex; align-items: center; height: 6px; margin-bottom: 1px;">
          <span style="width: 20px; font-size: 5.5px; color: var(--text-muted); text-align: right; margin-right: 3px; font-family: var(--font-mono); white-space: nowrap; overflow: hidden;">"${tokenLabels[r]}"</span>
          <div style="display: flex; gap: 0;">${cells}</div>
        </div>
      `;
    }

    // Output Head Values O (5 x 8)
    let outHTML = '';
    for (let r = 0; r < 5; r++) {
      const ops = getVals(r + 25, 8);
      let cells = '';
      for (let c = 0; c < 8; c++) {
        cells += `<span class="cell" data-type="matmul-top-o" data-row="${r}" data-col="${c}" data-val="${ops[c].toFixed(3)}" data-row-token="${tokenLabels[r]}" style="background-color: rgba(6, 182, 212, ${ops[c]}); width: 6px; height: 6px; border-radius: 0; border: 0.2px solid rgba(255,255,255,0.05);"></span>`;
      }
      outHTML += `
        <div style="display: flex; align-items: center; height: 6px; margin-bottom: 1px;">
          <span style="width: 20px; font-size: 5.5px; color: var(--text-muted); text-align: right; margin-right: 3px; font-family: var(--font-mono); white-space: nowrap; overflow: hidden;">"${tokenLabels[r]}"</span>
          <div style="display: flex; gap: 0;">${cells}</div>
        </div>
      `;
    }

    return `
      <div class="embed-vis-container" style="gap: 8px;">
        <div class="vis-title">Attention Weighted Values (A &times; V)</div>
        <div class="vis-subtitle" style="font-size: 7.5px; color: var(--text-secondary); margin-bottom: 2px;">
          Multiplies the Softmax Attention Probabilities $A$ by the Values $V$. Each output representation is a weighted sum of the values from all past token context positions.
        </div>
        
        <div style="display: flex; align-items: center; justify-content: space-between; width: 100%; gap: 4px; background: rgba(15, 23, 42, 0.4); padding: 8px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.06);">
          <!-- Softmax Probabilities A -->
          <div style="display: flex; flex-direction: column; align-items: center;">
            <div style="font-size: 7px; font-weight: bold; color: #a78bfa; margin-bottom: 4px; text-transform: uppercase; font-family: var(--font-mono);">Softmax A (5 &times; 5)</div>
            <div style="display: flex; margin-left: 23px; font-family: var(--font-mono); font-size: 5px; text-align: center; color: var(--text-muted); width: 30px; margin-bottom: 1.5px; gap: 0;">
              <span style="flex: 1;">"AI"</span>
              <span style="flex: 1;">"is"</span>
              <span style="flex: 1;">"a"</span>
              <span style="flex: 1;">"db"</span>
              <span style="flex: 1;">"ed"</span>
            </div>
            <div style="display: flex; flex-direction: column;">${aHTML}</div>
          </div>
          
          <div style="font-size: 11px; font-weight: bold; color: var(--text-muted);">&times;</div>
          
          <!-- Values V -->
          <div style="display: flex; flex-direction: column; align-items: center;">
            <div style="font-size: 7px; font-weight: bold; color: #8b5cf6; margin-bottom: 4px; text-transform: uppercase; font-family: var(--font-mono);">Values V (5 &times; 64)</div>
            <div style="display: flex; flex-direction: column;">${vHTML}</div>
          </div>
          
          <div style="font-size: 11px; font-weight: bold; color: var(--text-muted);">=</div>
          
          <!-- Output O -->
          <div style="display: flex; flex-direction: column; align-items: center;">
            <div style="font-size: 7px; font-weight: bold; color: #06b6d4; margin-bottom: 4px; text-transform: uppercase; font-family: var(--font-mono);">Output (5 &times; 64)</div>
            <div style="display: flex; flex-direction: column;">${outHTML}</div>
          </div>
        </div>
      </div>
    `;
  }

  let rawScoresHTML = '';
  let maskedScoresHTML = '';
  
  for (let r = 0; r < state.T; r++) {
    let rawCells = '';
    let maskedCells = '';
    
    for (let c = 0; c < state.T; c++) {
      const rawVal = Math.sin((r * 3 + c * 5)) * 0.4 + 0.5;
      rawCells += `<span class="cell" style="background-color: rgba(255,255,255, ${rawVal})"></span>`;
      
      if (c <= r) {
        const maskedOpacity = 0.15 + (1.0 - (r - c) * 0.15) * 0.8;
        maskedCells += `<span class="cell" style="background-color: rgba(255,255,255, ${maskedOpacity})"></span>`;
      } else {
        maskedCells += `<span class="cell" style="background-color: rgba(255,255,255,0.015); border: 1px dotted rgba(255,255,255,0.05);"></span>`;
      }
    }
    
    rawScoresHTML += `<div class="vis-matrix-row"><span class="row-label" style="width:12px;">t_${r+1}</span><div class="cells">${rawCells}</div></div>`;
    maskedScoresHTML += `<div class="vis-matrix-row"><span class="row-label" style="width:12px;">t_${r+1}</span><div class="cells">${maskedCells}</div></div>`;
  }

  return `
    <div class="embed-vis-container">
      <div class="vis-title">Multi-Head Self-Attention Score Map</div>
      <div style="display: flex; flex-direction: column; gap: 10px; width: 100%;">
        
        <div class="tensor-section">
          <div class="vis-vector-label" style="text-align: left; font-size: 8px; font-weight: bold; color: var(--accent-color)">
            1. Raw Scores Q &times; K^T (T, T) &rarr; (${state.T}, ${state.T})
          </div>
          <div class="vis-matrix-grid" style="padding: 5px;">
            ${rawScoresHTML}
          </div>
        </div>
        
        <div class="tensor-section">
          <div class="vis-matrix-label" style="text-align: left; font-size: 8px; font-weight: bold; color: var(--accent-color)">
            2. Causal Masked &amp; Softmax Scores (T, T)
          </div>
          <div class="vis-matrix-grid" style="padding: 5px;">
            ${maskedScoresHTML}
          </div>
          <div class="vis-dots-note" style="margin-top: 1px; line-height: 1.2;">* Future token columns are causality-masked to -&infin; (zero opacity), preventing the model from looking ahead.</div>
        </div>
        
      </div>
    </div>
  `;
}

// 4. Layer Normalization Visualizer
function generateLayerNormVisHTML(nodeKey, state) {
  const C_cols = 128;
  
  // Helper to generate deterministic wave values
  function getVals(rowIdx, count, scale = 1.0) {
    const vals = [];
    for (let i = 0; i < count; i++) {
      const base = Math.sin((i + rowIdx * 13) * 0.15) * 1.4 + Math.cos((i - rowIdx * 8) * 0.28) * 0.7;
      vals.push(base * scale);
    }
    return vals;
  }

  // Generate Gamma (scales, centered around 1.0) and Beta (shifts, centered around 0.0)
  const gammaVals = [];
  const betaVals = [];
  for (let i = 0; i < C_cols; i++) {
    const gVal = 1.0 + Math.sin(i * 0.22) * 0.15;
    gammaVals.push(gVal);
    const bVal = Math.cos(i * 0.18) * 0.12;
    betaVals.push(bVal);
  }

  // Build rows for Step 1: Input Activations (with row-wise mean & stddev calculated)
  let inputRowsHTML = '';
  const tokenLabels = ["AI", "is", "a", "double", "edged"];
  const rowsData = [];

  for (let t = 0; t < state.T; t++) {
    const vals = getVals(t + 3, C_cols, 1.2);
    
    // Calculate Mean & Var for this specific row!
    let mean = 0;
    vals.forEach(v => mean += v);
    mean /= C_cols;

    let variance = 0;
    vals.forEach(v => variance += (v - mean) * (v - mean));
    variance /= C_cols;
    const std = Math.sqrt(variance + 1e-5);
    
    rowsData.push({ vals, mean, std });

    let cellsHTML = '';
    for (let c = 0; c < C_cols; c++) {
      const opacity = Math.max(0.02, Math.min(0.98, (vals[c] + 2.5) / 5.0));
      const label = tokenLabels[t] || `t_${t+1}`;
      cellsHTML += `<span class="cell" data-type="ln-input" data-row="${t}" data-col="${c}" data-val="${vals[c].toFixed(3)}" data-row-token="${label}" style="background-color: rgba(255, 255, 255, ${opacity}); border-radius: 0 !important; width: 2px; height: 8px; margin: 0;"></span>`;
    }
    
    const label = tokenLabels[t] || `t_${t+1}`;
    inputRowsHTML += `
      <tr style="height: 8px; border: none; padding: 0; margin: 0;">
        <td style="width: 32px; font-size: 7px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px;">"${label}"</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
        <td style="width: 62px; font-family: var(--font-mono); font-size: 6.5px; color: var(--text-secondary); text-align: left; padding-left: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px; overflow: hidden; white-space: nowrap;">
          &mu;:${mean.toFixed(2)} &sigma;:${std.toFixed(2)}
        </td>
      </tr>
    `;
  }

  // Build rows for Step 2: Normalized Activations
  let normRowsHTML = '';
  const normRowsData = [];
  for (let t = 0; t < state.T; t++) {
    const { vals, mean, std } = rowsData[t];
    const normVals = vals.map(v => (v - mean) / std);
    normRowsData.push(normVals);

    let cellsHTML = '';
    for (let c = 0; c < C_cols; c++) {
      const opacity = Math.max(0.02, Math.min(0.98, (normVals[c] + 2.0) / 4.0));
      const label = tokenLabels[t] || `t_${t+1}`;
      cellsHTML += `<span class="cell" data-type="ln-norm" data-row="${t}" data-col="${c}" data-val="${normVals[c].toFixed(3)}" data-row-token="${label}" style="background-color: rgba(255, 255, 255, ${opacity}); border-radius: 0 !important; width: 2px; height: 8px; margin: 0;"></span>`;
    }
    
    const label = tokenLabels[t] || `t_${t+1}`;
    normRowsHTML += `
      <tr style="height: 8px; border: none; padding: 0; margin: 0;">
        <td style="width: 32px; font-size: 7px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px;">"${label}"</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
        <td style="width: 62px; font-family: var(--font-mono); font-size: 6.5px; color: #10b981; text-align: left; padding-left: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px; overflow: hidden; white-space: nowrap;">
          &mu;:0.00 &sigma;:1.00
        </td>
      </tr>
    `;
  }

  // Step 3: Gamma & Beta Single-Row Heatmaps
  let gammaCellsHTML = '';
  let betaCellsHTML = '';
  for (let c = 0; c < C_cols; c++) {
    const gOpacity = Math.max(0.1, Math.min(0.98, gammaVals[c] / 1.3));
    gammaCellsHTML += `<span class="cell" data-type="ln-gamma" data-col="${c}" data-val="${gammaVals[c].toFixed(3)}" style="background-color: rgba(255, 255, 255, ${gOpacity}); border-radius: 0 !important; width: 2px; height: 8px; margin: 0;"></span>`;
    
    const bOpacity = Math.max(0.02, Math.min(0.98, (betaVals[c] + 0.3) / 0.6));
    betaCellsHTML += `<span class="cell" data-type="ln-beta" data-col="${c}" data-val="${betaVals[c].toFixed(3)}" style="background-color: rgba(255, 255, 255, ${bOpacity}); border-radius: 0 !important; width: 2px; height: 8px; margin: 0;"></span>`;
  }

  // Build rows for Step 4: Output Activations (y = x_hat * gamma + beta)
  let outputRowsHTML = '';
  for (let t = 0; t < state.T; t++) {
    const normVals = normRowsData[t];
    const outVals = normVals.map((v, c) => v * gammaVals[c] + betaVals[c]);

    let cellsHTML = '';
    for (let c = 0; c < C_cols; c++) {
      const opacity = Math.max(0.02, Math.min(0.98, (outVals[c] + 2.0) / 4.0));
      const label = tokenLabels[t] || `t_${t+1}`;
      cellsHTML += `<span class="cell" data-type="ln-output" data-row="${t}" data-col="${c}" data-val="${outVals[c].toFixed(3)}" data-row-token="${label}" style="background-color: rgba(255, 255, 255, ${opacity}); border-radius: 0 !important; width: 2px; height: 8px; margin: 0;"></span>`;
    }
    
    const label = tokenLabels[t] || `t_${t+1}`;
    outputRowsHTML += `
      <tr style="height: 8px; border: none; padding: 0; margin: 0;">
        <td style="width: 32px; font-size: 7px; color: var(--text-muted); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px;">"${label}"</td>
        <td style="padding: 0; margin: 0; border: none; line-height: 0;">
          <div style="display: flex; gap: 0;">${cellsHTML}</div>
        </td>
        <td style="width: 62px; font-family: var(--font-mono); font-size: 6.5px; color: #10b981; text-align: left; padding-left: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px; overflow: hidden; white-space: nowrap;">
          Scale &amp; Shift
        </td>
      </tr>
    `;
  }  return `
    <div class="embed-vis-container" style="gap: 8px;">
      <div class="vis-title">Layer Normalization Flow (Row-Wise)</div>
      
      <div style="display: flex; flex-direction: column; gap: 8px; width: 100%;">
        
        <!-- STEP 1: Input -->
        <div class="tensor-section">
          <div class="vis-vector-label" style="text-align: left; font-size: 8px; font-weight: bold; color: var(--accent-color)">
            1. Input Activations X (${state.B}, ${state.T}, ${state.C}) &rarr; &mu;, &sigma; calculated per row!
          </div>
          <div class="vis-matrix-grid" style="gap: 0px; padding: 6px; border-radius: 0px !important;">
            <table style="border-collapse: collapse; border-spacing: 0; width: 100%; border: none; background: transparent; table-layout: fixed; padding: 0; margin: 0; border-radius: 0px !important;">
              <tbody>
                ${inputRowsHTML}
              </tbody>
            </table>
          </div>
        </div>
        
        <!-- STEP 2: Normalized -->
        <div class="tensor-section">
          <div class="vis-vector-label" style="text-align: left; font-size: 8px; font-weight: bold; color: var(--accent-color)">
            2. Row Normalization X&#770; = (X - &mu;) / &sigma;
          </div>
          <div class="vis-matrix-grid" style="gap: 0px; padding: 6px; border-radius: 0px !important;">
            <table style="border-collapse: collapse; border-spacing: 0; width: 100%; border: none; background: transparent; table-layout: fixed; padding: 0; margin: 0; border-radius: 0px !important;">
              <tbody>
                ${normRowsHTML}
              </tbody>
            </table>
          </div>
        </div>
        
        <!-- STEP 3: Gamma & Beta -->
        <div class="tensor-section">
          <div class="vis-vector-label" style="text-align: left; font-size: 8px; font-weight: bold; color: var(--accent-color)">
            3. Shared Learnable Scaling &amp; Shifting Vectors (C = ${state.C})
          </div>
          <div class="vis-matrix-grid" style="gap: 0px; padding: 6px; border-radius: 0px !important;">
            <table style="border-collapse: collapse; border-spacing: 0; width: 100%; border: none; background: transparent; table-layout: fixed; padding: 0; margin: 0; border-radius: 0px !important;">
              <tbody>
                <tr style="height: 8px; border: none; padding: 0; margin: 0;">
                  <td style="width: 32px; font-size: 7px; color: var(--text-secondary); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px;">Scale &gamma;</td>
                  <td style="padding: 0; margin: 0; border: none; line-height: 0;">
                    <div style="display: flex; gap: 0;">${gammaCellsHTML}</div>
                  </td>
                  <td style="width: 62px; font-family: var(--font-mono); font-size: 6.5px; color: var(--text-secondary); text-align: left; padding-left: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px; overflow: hidden; white-space: nowrap;">Initialize: 1s</td>
                </tr>
                <tr style="height: 8px; border: none; padding: 0; margin: 0;">
                  <td style="width: 32px; font-size: 7px; color: var(--text-secondary); font-family: var(--font-mono); text-align: right; padding-right: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px;">Shift &beta;</td>
                  <td style="padding: 0; margin: 0; border: none; line-height: 0;">
                    <div style="display: flex; gap: 0;">${betaCellsHTML}</div>
                  </td>
                  <td style="width: 62px; font-family: var(--font-mono); font-size: 6.5px; color: var(--text-secondary); text-align: left; padding-left: 4px; border: none; background: transparent; vertical-align: middle; line-height: 8px; overflow: hidden; white-space: nowrap;">Initialize: 0s</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
 
        <!-- STEP 4: Output -->
        <div class="tensor-section">
          <div class="vis-output-label" style="text-align: left; font-size: 8px; font-weight: bold; color: #10b981">
            4. Output Y = X&#770; &odot; &gamma; + &beta;
          </div>
          <div class="vis-matrix-grid" style="gap: 0px; padding: 6px; border-radius: 0px !important;">
            <table style="border-collapse: collapse; border-spacing: 0; width: 100%; border: none; background: transparent; table-layout: fixed; padding: 0; margin: 0; border-radius: 0px !important;">
              <tbody>
                ${outputRowsHTML}
              </tbody>
            </table>
          </div>
          <div class="vis-dots-note" style="margin-top: 2px; line-height: 1.25; color: var(--accent-color);">
            * Hover output cells to see the channel-wise vertical alignment across inputs, normalization, and parameters.
          </div>
        </div>
        
      </div>
    </div>
  `;
}

// 5. Output Probability Distribution (Softmax next token candidates with Temperature, Top-K, Top-P)
function generateSoftmaxVisHTML(state) {
  const candidates = [
    { id: 0, word: "edges", prob: 0.72 },
    { id: 1, word: "concept", prob: 0.16 },
    { id: 2, word: "systems", prob: 0.08 },
    { id: 3, word: "networks", prob: 0.03 },
    { id: 4, word: "technologies", prob: 0.01 }
  ];

  let barsHTML = '';
  candidates.forEach(cand => {
    const widthPct = cand.prob * 100;
    barsHTML += `
      <div style="display: flex; flex-direction: column; gap: 2px; width: 100%; transition: opacity 0.2s;" id="softmax-lbl-${cand.id}">
        <div style="display: flex; justify-content: space-between; font-family: var(--font-mono); font-size: 8px; color: var(--text-secondary);">
          <span>"${cand.word}"</span>
          <span id="softmax-pct-${cand.id}">${widthPct.toFixed(0)}%</span>
        </div>
        <div style="width: 100%; height: 8px; background: rgba(255,255,255,0.04); border-radius: 4px; overflow: hidden; border: 1px solid rgba(255,255,255,0.06);">
          <div id="softmax-bar-${cand.id}" style="width: ${widthPct}%; height: 100%; background: linear-gradient(90deg, rgba(16,185,129,0.3), rgba(16,185,129,0.85)); box-shadow: 0 0 5px rgba(16,185,129,0.5); transition: width 0.2s, background 0.2s, box-shadow 0.2s;"></div>
        </div>
      </div>
    `;
  });

  return `
    <div class="embed-vis-container" style="gap: 12px; padding: 4px;">
      <div class="vis-title">Softmax Next Token Probabilities (B, T, V)</div>
      
      <!-- CONTROLS PANEL -->
      <div style="display: flex; flex-direction: column; gap: 8px; background: rgba(15, 23, 42, 0.45); border: 1px solid rgba(255,255,255,0.06); border-radius: 6px; padding: 10px; width: 100%;">
        <!-- Temperature slider -->
        <div style="display: flex; flex-direction: column; gap: 3px;">
          <div style="display: flex; justify-content: space-between; font-size: 8.5px; font-weight: bold; color: var(--text-secondary); font-family: var(--font-mono);">
            <span>Temperature (T): <span id="lbl-temp" style="color: #38bdf8;">1.0</span></span>
            <span style="color: var(--text-muted); font-size: 7.5px;">low = confident | high = random</span>
          </div>
          <input type="range" id="softmax-temp" min="0.1" max="3.0" step="0.1" value="1.0" oninput="window.updateSoftmaxVis()" style="width: 100%; height: 4px; cursor: pointer; accent-color: #38bdf8; background: rgba(255,255,255,0.1); border-radius: 2px;" />
        </div>
        
        <!-- Top-K slider -->
        <div style="display: flex; flex-direction: column; gap: 3px;">
          <div style="display: flex; justify-content: space-between; font-size: 8.5px; font-weight: bold; color: var(--text-secondary); font-family: var(--font-mono);">
            <span>Top-K: <span id="lbl-topk" style="color: #a78bfa;">5</span></span>
            <span style="color: var(--text-muted); font-size: 7.5px;">keep only top K choices</span>
          </div>
          <input type="range" id="softmax-topk" min="1" max="5" step="1" value="5" oninput="window.updateSoftmaxVis()" style="width: 100%; height: 4px; cursor: pointer; accent-color: #a78bfa; background: rgba(255,255,255,0.1); border-radius: 2px;" />
        </div>
        
        <!-- Top-P slider -->
        <div style="display: flex; flex-direction: column; gap: 3px;">
          <div style="display: flex; justify-content: space-between; font-size: 8.5px; font-weight: bold; color: var(--text-secondary); font-family: var(--font-mono);">
            <span>Top-P (Nucleus): <span id="lbl-topp" style="color: #34d399;">1.00</span></span>
            <span style="color: var(--text-muted); font-size: 7.5px;">cumulative probability sum</span>
          </div>
          <input type="range" id="softmax-topp" min="0.1" max="1.0" step="0.05" value="1.0" oninput="window.updateSoftmaxVis()" style="width: 100%; height: 4px; cursor: pointer; accent-color: #34d399; background: rgba(255,255,255,0.1); border-radius: 2px;" />
        </div>
      </div>
      
      <!-- CANDIDATES LIST -->
      <div class="tensor-section" style="width: 100%;">
        <div class="vis-vector-label" style="text-align: left; font-size: 8.5px; font-weight: bold; margin-bottom: 6px; color: var(--accent-color)">
          Candidate Probabilities (Normalized)
        </div>
        <div style="display: flex; flex-direction: column; gap: 8px; width: 100%;">
          ${barsHTML}
        </div>
      </div>
    </div>
  `;
}

// Global update logic for interactive Softmax parameter adjusting
window.updateSoftmaxVis = function() {
  const tempInput = document.getElementById('softmax-temp');
  const topKInput = document.getElementById('softmax-topk');
  const topPInput = document.getElementById('softmax-topp');
  
  if (!tempInput || !topKInput || !topPInput) return;
  
  const T = parseFloat(tempInput.value);
  const K = parseInt(topKInput.value);
  const P = parseFloat(topPInput.value);
  
  // Update value tags
  document.getElementById('lbl-temp').textContent = T.toFixed(1);
  document.getElementById('lbl-topk').textContent = K;
  document.getElementById('lbl-topp').textContent = P.toFixed(2);
  
  const candidates = [
    { id: 0, word: "edges", logit: 2.0 },
    { id: 1, word: "concept", logit: 0.5 },
    { id: 2, word: "systems", logit: -0.2 },
    { id: 3, word: "networks", logit: -1.2 },
    { id: 4, word: "technologies", logit: -2.5 }
  ];
  
  // 1. Temp scale
  let tempLogits = candidates.map(c => ({
    ...c,
    scaledLogit: c.logit / T
  }));
  
  // Sort descending
  tempLogits.sort((a, b) => b.scaledLogit - a.scaledLogit);
  
  // 2. Top-K Filter
  let kFiltered = tempLogits.map((c, idx) => ({
    ...c,
    isKFiltered: idx >= K
  }));
  
  // 3. Softmax
  let sumExp = 0;
  kFiltered.forEach(c => {
    if (!c.isKFiltered) {
      c.exp = Math.exp(c.scaledLogit);
      sumExp += c.exp;
    } else {
      c.exp = 0;
    }
  });
  
  kFiltered.forEach(c => {
    c.prob = c.isKFiltered ? 0 : c.exp / sumExp;
  });
  
  // 4. Top-P Filter
  kFiltered.sort((a, b) => b.prob - a.prob);
  let cumSum = 0;
  for (let i = 0; i < kFiltered.length; i++) {
    if (kFiltered[i].prob === 0) {
      kFiltered[i].isPFiltered = true;
      continue;
    }
    cumSum += kFiltered[i].prob;
    kFiltered[i].isPFiltered = false;
    if (cumSum >= P) {
      for (let j = i + 1; j < kFiltered.length; j++) {
        kFiltered[j].isPFiltered = true;
      }
      break;
    }
  }
  
  // 5. Re-normalize
  let finalSum = 0;
  kFiltered.forEach(c => {
    if (!c.isKFiltered && !c.isPFiltered) {
      finalSum += c.prob;
    }
  });
  
  kFiltered.forEach(c => {
    if (!c.isKFiltered && !c.isPFiltered) {
      c.finalProb = c.prob / (finalSum || 1.0);
    } else {
      c.finalProb = 0;
    }
  });
  
  // Return to stable display ID order
  kFiltered.sort((a, b) => a.id - b.id);
  
  // Update DOM elements
  kFiltered.forEach(c => {
    const barEl = document.getElementById(`softmax-bar-${c.id}`);
    const percentEl = document.getElementById(`softmax-pct-${c.id}`);
    const labelEl = document.getElementById(`softmax-lbl-${c.id}`);
    
    if (barEl && percentEl && labelEl) {
      const pctVal = c.finalProb * 100;
      barEl.style.width = `${pctVal}%`;
      percentEl.textContent = `${pctVal.toFixed(0)}%`;
      
      if (c.isKFiltered || c.isPFiltered) {
        labelEl.style.opacity = '0.35';
        labelEl.style.textDecoration = 'line-through';
        barEl.style.background = 'rgba(148, 163, 184, 0.2)';
        barEl.style.boxShadow = 'none';
      } else {
        labelEl.style.opacity = '1.0';
        labelEl.style.textDecoration = 'none';
        barEl.style.background = 'linear-gradient(90deg, rgba(16,185,129,0.3), rgba(16,185,129,0.85))';
        barEl.style.boxShadow = '0 0 5px rgba(16, 185, 129, 0.5)';
      }
    }
  });
};

// ==========================================
// 3D DISTRIBUTED TRAINING VISUALIZER LOGIC
// ==========================================

const groupColors = [
  '#6366f1', // Indigo / Purple
  '#10b981', // Emerald / Green
  '#f59e0b', // Amber / Gold
  '#ec4899', // Pink / Rose
  '#06b6d4', // Cyan
  '#f97316', // Orange
  '#8b5cf6', // Violet
  '#ef4444', // Red
  '#14b8a6', // Teal
  '#a855f7', // Purple
  '#3b82f6', // Blue
  '#eab308'  // Yellow
];

// Helper to check if configuration is valid
function validateDistConfig() {
  distState.gpus = distState.tp * distState.pp * distState.dp;
  
  const gpusValEl = document.getElementById('val-gpus');
  if (gpusValEl) {
    gpusValEl.innerText = distState.gpus;
  }
  return true;
}

// Generate the coordinate (pp, tp, dp) from GPU rank index
function getGpuCoordinate(rank) {
  const dp_tp = distState.dp * distState.tp;
  const pp_idx = Math.floor(rank / dp_tp);
  const remainder = rank % dp_tp;
  const dp_idx = Math.floor(remainder / distState.tp);
  const tp_idx = remainder % distState.tp;
  return { pp: pp_idx, dp: dp_idx, tp: tp_idx };
}

// Get the GPU rank index from coordinate
function getGpuRank(pp, tp, dp) {
  return pp * (distState.dp * distState.tp) + dp * distState.tp + tp;
}

// Render dynamic architectural sharding map
function drawDistributedShardingMap() {
  const container = document.getElementById('distributed-svg-container');
  if (!container) return;

  const DP = distState.dp;
  const PP = distState.pp;
  const TP = distState.tp;

  // Layout geometry constants
  const colWidth = 260;
  const colSpacing = 60;
  const stageHeight = 225;
  const stageSpacing = 40;
  const marginX = 40;
  const marginY = 60;

  const svgWidth = DP * colWidth + (DP - 1) * colSpacing + marginX * 2;
  const svgHeight = PP * stageHeight + (PP - 1) * stageSpacing + marginY + 40;

  // Let's start assembling the SVG string
  let svg = `<svg width="${svgWidth}" height="${svgHeight}" viewBox="0 0 ${svgWidth} ${svgHeight}" style="background-color: transparent;">`;

  // Draw DP Columns headers and grids
  for (let d = 0; d < DP; d++) {
    const colX = marginX + d * (colWidth + colSpacing);
    const colCenterX = colX + colWidth / 2;
    
    // Draw column labels
    const startIdx = d * (state.B / DP);
    const endIdx = startIdx + (state.B / DP);
    svg += `
      <text x="${colCenterX}" y="30" class="dist-col-label-svg">Data Replica ${d}</text>
      <text x="${colCenterX}" y="45" class="dist-col-sublabel-svg">Processes Batch Slice [${startIdx.toFixed(0)}:${endIdx.toFixed(0)}]</text>
    `;
    
    // Draw a subtle vertical line guiding the columns
    svg += `<line x1="${colCenterX}" y1="55" x2="${colCenterX}" y2="${svgHeight - 20}" stroke="rgba(255, 255, 255, 0.03)" stroke-width="2" stroke-dasharray="8 8" />`;
  }

  // Determine stage details for layers
  const layersPerStage = Math.ceil(state.N / PP);

  // Draw PP Stages and layers
  for (let p = 0; p < PP; p++) {
    const stageY = marginY + p * (stageHeight + stageSpacing);
    const startLayer = p * layersPerStage + 1;
    const endLayer = Math.min(state.N, startLayer + layersPerStage - 1);
    
    // Stage labels on the far left margin
    svg += `
      <text x="15" y="${stageY + stageHeight / 2}" transform="rotate(-90 15 ${stageY + stageHeight / 2})" class="dist-stage-label-svg" text-anchor="middle">
        STAGE ${p} (L${startLayer}-${endLayer})
      </text>
    `;

    // Loop through DP columns to draw PP boxes and contents
    for (let d = 0; d < DP; d++) {
      const colX = marginX + d * (colWidth + colSpacing);
      
      // Determine bounding box labels and GPUs in this box
      let gpusInBox = [];
      for (let t = 0; t < TP; t++) {
        gpusInBox.push(getGpuRank(p, t, d));
      }
      const gpuListText = gpusInBox.map(g => `GPU ${g}`).join(', ');
      
      // Color PP box border uniquely by PP stage to highlight pipeline bounds
      const ppColor = groupColors[p % groupColors.length];
      
      // Draw PP Stage Bounding Box (represent GPU boundaries)
      svg += `
        <rect x="${colX}" y="${stageY}" width="${colWidth}" height="${stageHeight}" class="dist-stage-box" style="stroke: ${ppColor}88;" />
        <text x="${colX + 15}" y="${stageY + 22}" fill="${ppColor}" font-size="10" font-weight="700" font-family="var(--font-sans)">PP Stage ${p} (${gpuListText})</text>
      `;

      // Draw sharded layers inside this PP stage box
      // Let's position 2 layers vertically inside each stage box
      const layer1Y = stageY + 38;
      const layer2Y = stageY + 128;
      const layerCardWidth = colWidth - 30;
      const layerCardHeight = 75;
      const layerX = colX + 15;

      // Layer names based on stage index
      let layer1Name = `Transformer Layer ${startLayer}`;
      let layer2Name = `Transformer Layer ${endLayer}`;
      let isFirstStage = (p === 0);
      let isLastStage = (p === PP - 1);

      if (isFirstStage) {
        layer1Name = "Word Embedding Table";
      }
      if (isLastStage) {
        layer2Name = "Output Projection (LM Head)";
      }

      // Draw Layer 1
      svg += drawLayerCard(layerX, layer1Y, layerCardWidth, layerCardHeight, layer1Name, p, d, TP, isFirstStage ? 'embedding' : 'attention');
      
      // Draw Layer 2
      svg += drawLayerCard(layerX, layer2Y, layerCardWidth, layerCardHeight, layer2Name, p, d, TP, isLastStage ? 'projection' : 'mlp');

      // Draw connections (arrows) between layer cards
      const centerX = layerX + layerCardWidth / 2;
      svg += `
        <line x1="${centerX}" y1="${layer1Y + layerCardHeight}" x2="${centerX}" y2="${layer2Y}" stroke="rgba(255,255,255,0.15)" stroke-width="1.5" marker-end="url(#arrow)" />
      `;

      // If there is a next stage, draw pipeline arrow to next stage
      if (p < PP - 1) {
        const nextStageY = stageY + stageHeight + stageSpacing;
        svg += `
          <line x1="${centerX}" y1="${stageY + stageHeight}" x2="${centerX}" y2="${stageY + stageHeight + stageSpacing - 8}" stroke="${ppColor}" stroke-width="2" stroke-dasharray="3,3" marker-end="url(#arrow)" />
          <text x="${centerX + 8}" y="${stageY + stageHeight + stageSpacing/2}" fill="${ppColor}" font-size="8" font-weight="600" font-family="var(--font-mono)">P2P Activations</text>
        `;
      }
    }
  }

  // Draw arrow marker definitions (if not already defined)
  svg += `
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
        <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="rgba(255,255,255,0.2)" />
      </marker>
    </defs>
  `;

  svg += `</svg>`;
  container.innerHTML = svg;

  // Add interactive event listeners to dynamic SVG shards
  addSvgListeners();
}

// Draw a single sharded layer card in SVG
function drawLayerCard(x, y, width, height, title, ppIdx, dpIdx, TP, type) {
  let cardHtml = `
    <!-- Layer card panel -->
    <g>
      <rect x="${x}" y="${y}" width="${width}" height="${height}" class="dist-layer-card" />
      <text x="${x + 10}" y="${y + 18}" class="dist-layer-title">${title}</text>
  `;

  // Draw TP Shard division inside the card
  const shardAreaY = y + 26;
  const shardAreaHeight = height - 36;
  const shardAreaWidth = width - 20;
  const shardX = x + 10;
  
  const shardWidth = shardAreaWidth / TP;

  for (let t = 0; t < TP; t++) {
    const gpuRank = getGpuRank(ppIdx, t, dpIdx);
    // Color code the sharded blocks inside the layer by their TP Group Index (t)
    const color = groupColors[t % groupColors.length];

    // Card shard attributes
    const segmentX = shardX + t * shardWidth;
    
    cardHtml += `
      <rect x="${segmentX}" y="${shardAreaY}" width="${shardWidth - 4}" height="${shardAreaHeight}" 
            class="dist-tensor-shard" 
            style="fill: ${color}cc;" 
            data-gpu="${gpuRank}" 
            data-pp="${ppIdx}" 
            data-tp="${t}" 
            data-dp="${dpIdx}" 
            data-layer="${type}" 
            data-layername="${title}" />
      <text x="${segmentX + (shardWidth - 4) / 2}" y="${shardAreaY + shardAreaHeight / 2}" class="dist-shard-label">GPU ${gpuRank}</text>
    `;
  }

  cardHtml += `</g>`;
  return cardHtml;
}

// Add SVG sharded tensor interactive hover listeners
function addSvgListeners() {
  const shards = document.querySelectorAll('.dist-tensor-shard');
  shards.forEach(shard => {
    shard.addEventListener('mouseenter', () => {
      // Highlight matching GPU shards across the model diagram
      const rank = shard.getAttribute('data-gpu');
      document.querySelectorAll(`.dist-tensor-shard[data-gpu="${rank}"]`).forEach(el => {
        el.style.filter = 'brightness(1.4)';
        el.style.stroke = '#ffffff';
        el.style.strokeWidth = '1.5px';
      });

      // Update the Shard Inspector with this shard's details
      const pp = parseInt(shard.getAttribute('data-pp'));
      const tp = parseInt(shard.getAttribute('data-tp'));
      const dp = parseInt(shard.getAttribute('data-dp'));
      const layerType = shard.getAttribute('data-layer');
      const layerName = shard.getAttribute('data-layername');

      updateShardInspector(rank, pp, tp, dp, layerType, layerName);
    });

    shard.addEventListener('mouseleave', () => {
      // Reset filter on all matching shards
      const rank = shard.getAttribute('data-gpu');
      document.querySelectorAll(`.dist-tensor-shard[data-gpu="${rank}"]`).forEach(el => {
        el.style.filter = 'none';
        el.style.stroke = 'rgba(0, 0, 0, 0.15)';
        el.style.strokeWidth = '1px';
      });
    });
  });
}

// Update Shard Inspector Panel
function updateShardInspector(gpuRank, pp, tp, dp, layerType, layerName) {
  const badge = document.getElementById('shard-insp-badge');
  const labelGpu = document.getElementById('shard-insp-gpu');
  const coord = document.getElementById('shard-insp-coord');
  const layer = document.getElementById('shard-insp-layer');
  const dataRange = document.getElementById('shard-insp-data-range');
  const shape = document.getElementById('shard-insp-shape');
  const mem = document.getElementById('shard-insp-mem');

  if (!badge) return;

  badge.textContent = `GPU ${gpuRank} SHARD`;
  labelGpu.textContent = `GPU Rank #${gpuRank} (of ${distState.gpus} total GPUs)`;
  coord.textContent = `PP Stage: ${pp} | TP Group: ${tp} | DP Replica: ${dp}`;
  layer.textContent = layerName;

  // Local batch size
  const localB = state.B / (distState.dp || 1);
  const startIdx = dp * localB;
  const endIdx = startIdx + localB;
  dataRange.textContent = `Microbatch item range: [${startIdx.toFixed(0)}:${endIdx.toFixed(0)}]`;

  // Calculate local sharded matrix size & shape
  let shapeText = '';
  let sizeInBytes = 0;
  const floatSize = 2; // FP16 (2 bytes)

  if (layerType === 'embedding') {
    const shardedV = Math.ceil(state.V / (distState.tp || 1));
    shapeText = `(${shardedV}, ${state.C})`;
    sizeInBytes = shardedV * state.C * floatSize;
  } else if (layerType === 'attention') {
    const localC = state.C / (distState.tp || 1);
    shapeText = `(${state.C}, ${Math.round(3 * localC)})`;
    sizeInBytes = state.C * (3 * localC) * floatSize;
  } else if (layerType === 'mlp') {
    const localC = state.C / (distState.tp || 1);
    shapeText = `Gate/Up Projection: (${state.C}, ${Math.round(4 * localC)})`;
    sizeInBytes = state.C * (4 * localC) * floatSize;
  } else if (layerType === 'projection') {
    const shardedV = Math.ceil(state.V / (distState.tp || 1));
    shapeText = `(${state.C}, ${shardedV})`;
    sizeInBytes = state.C * shardedV * floatSize;
  }

  shape.textContent = `Weights Shape: ${shapeText}`;
  mem.textContent = formatMemorySize(sizeInBytes);
}

// Update GPU values and stats
function updateDistributedView() {
  const isValid = validateDistConfig();
  
  const memPerGpuEl = document.getElementById('stat-mem-per-gpu');
  const memBreakdownEl = document.getElementById('breakdown-mem-per-gpu');
  const tpCommEl = document.getElementById('stat-tp-comm');
  const ppCommEl = document.getElementById('stat-pp-comm');
  const dpCommEl = document.getElementById('stat-dp-comm');
  const ppBubbleEl = document.getElementById('stat-pp-bubble');

  if (!isValid) {
    if (memPerGpuEl) memPerGpuEl.innerText = 'N/A';
    if (memBreakdownEl) memBreakdownEl.innerHTML = '<p class="text-warning">Invalid parallelism configurations</p>';
    if (tpCommEl) tpCommEl.innerText = 'N/A';
    if (ppCommEl) ppCommEl.innerText = 'N/A';
    if (dpCommEl) dpCommEl.innerText = 'N/A';
    if (ppBubbleEl) ppBubbleEl.innerText = 'N/A';
    
    const svgContainer = document.getElementById('distributed-svg-container');
    if (svgContainer) svgContainer.innerHTML = '<p class="text-warning">Please adjust configuration sliders to form a valid TP &times; PP allocation.</p>';
    return;
  }
  
  // Render/Update the architectural map
  drawDistributedShardingMap();

  // Update stats cards
  const floatSize = 2; // FP16 (2 bytes)
  
  // Calculate total params for N layers
  let paramsPerLayer = 0;
  if (state.model === 'gpt2') {
    const attnParams = (3 * state.C * state.C) + (state.C * state.C);
    const mlpParams = (state.C * 4 * state.C) + (4 * state.C * state.C);
    const lnParams = 2 * state.C + 2 * state.C;
    paramsPerLayer = attnParams + mlpParams + lnParams;
  } else { // llama3
    const attnParams = (state.C * state.C) + (state.C * (state.C / 4)) + (state.C * (state.C / 4)) + (state.C * state.C);
    const hMLP = Math.round(8/3 * state.C);
    const mlpParams = (state.C * hMLP) + (state.C * hMLP) + (hMLP * state.C);
    paramsPerLayer = attnParams + mlpParams;
  }
  
  const totalLayersPerStage = Math.ceil(state.N / distState.pp);
  
  // Weights per GPU sharded by TP
  const weightsPerGpu = (paramsPerLayer * totalLayersPerStage / distState.tp);
  const weightsMem = weightsPerGpu * floatSize;
  
  // Activations per layer: B_local * T * C
  const localB = state.B / distState.dp;
  const activationFloatsPerLayer = localB * distState.T * state.C;
  const actMemPerLayer = 34 * activationFloatsPerLayer * floatSize;
  const totalActMem = actMemPerLayer * totalLayersPerStage;
  
  // KV Cache memory
  const kvCacheMem = 2 * localB * distState.T * state.C * totalLayersPerStage * floatSize / distState.tp;
  const totalGpuMem = weightsMem + totalActMem + kvCacheMem;
  
  // Accelerator fitting stats
  const acc = ACCELERATORS[distState.selectedAccelerator || 'nvidia-a100-80'];
  const usagePercent = (totalGpuMem / acc.memBytes) * 100;
  
  let statusBadge = '';
  if (usagePercent > 100) {
    statusBadge = `<span class="badge" style="background: rgba(239, 68, 68, 0.15); color: var(--coral); padding: 2px 6px; border-radius: 4px; font-size: 10px; margin-left: 8px; font-weight:700;">OOM</span>`;
  } else if (usagePercent > 75) {
    statusBadge = `<span class="badge" style="background: rgba(234, 179, 8, 0.15); color: var(--gold); padding: 2px 6px; border-radius: 4px; font-size: 10px; margin-left: 8px; font-weight:700;">Tight</span>`;
  } else {
    statusBadge = `<span class="badge" style="background: rgba(16, 185, 129, 0.15); color: var(--emerald); padding: 2px 6px; border-radius: 4px; font-size: 10px; margin-left: 8px; font-weight:700;">Fits</span>`;
  }
  
  if (memPerGpuEl) {
    memPerGpuEl.innerHTML = `${formatMemorySize(totalGpuMem)} ${statusBadge}`;
    const memLabelEl = memPerGpuEl.nextElementSibling;
    if (memLabelEl) {
      memLabelEl.innerHTML = `Memory footprint per ${acc.type} (${usagePercent.toFixed(1)}% of ${acc.name})`;
    }
  }
  if (memBreakdownEl) {
    memBreakdownEl.innerHTML = `
      <div style="display:flex; justify-content:space-between; margin-bottom: 4px;">
        <span>Weights (${(weightsPerGpu / 1e6).toFixed(1)}M params)</span>
        <span style="color: var(--pink); font-family:var(--font-mono);">${formatMemorySize(weightsMem)}</span>
      </div>
      <div style="display:flex; justify-content:space-between; margin-bottom: 4px;">
        <span>Activations (local batch=${localB.toFixed(1)})</span>
        <span style="color: var(--gold); font-family:var(--font-mono);">${formatMemorySize(totalActMem)}</span>
      </div>
      <div style="display:flex; justify-content:space-between;">
        <span>KV Cache</span>
        <span style="color: var(--blue); font-family:var(--font-mono);">${formatMemorySize(kvCacheMem)}</span>
      </div>
    `;
  }
  
  // TP communication volume per layer
  const tpCommBytes = 2 * localB * distState.T * state.C * floatSize;
  if (tpCommEl) tpCommEl.innerText = formatMemorySize(tpCommBytes);
  
  // PP communication volume between stages
  const ppCommBytes = localB * distState.T * state.C * floatSize;
  if (ppCommEl) ppCommEl.innerText = formatMemorySize(ppCommBytes);
  
  // DP gradient communication volume
  const dpCommBytes = weightsMem;
  if (dpCommEl) dpCommEl.innerText = formatMemorySize(dpCommBytes);
  
  // Pipeline Bubble Ratio
  const numMicrobatches = Math.max(1, Math.round(localB * 4));
  const bubbleRatio = (distState.pp - 1) / (distState.pp - 1 + numMicrobatches);
  if (ppBubbleEl) ppBubbleEl.innerText = `${(bubbleRatio * 100).toFixed(1)}%`;
  
  // Default to inspect first GPU shard
  updateShardInspector(0, 0, 0, 0, 'embedding', 'Word Embedding Table');
}

function formatMemorySize(bytes) {
  if (bytes === 0) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
}

// Route handler for SPA URL routing
function handleRoute() {
  const path = window.location.pathname;
  
  const archTabBtn = document.getElementById('tab-btn-architecture');
  const distTabBtn = document.getElementById('tab-btn-distributed');
  const archView = document.getElementById('architecture-view');
  const distView = document.getElementById('distributed-view');
  
  const sidebarArchConfig = document.getElementById('config-section-architecture');
  const sidebarArchStats = document.getElementById('stats-section-architecture');
  const sidebarArchTips = document.getElementById('tips-section-architecture');
  const sidebarDistConfig = document.getElementById('config-section-distributed');
  const sidebarDistStats = document.getElementById('stats-section-distributed');

  if (!archTabBtn || !distTabBtn) return;

  if (path === '/distributed-training') {
    distTabBtn.classList.add('active');
    archTabBtn.classList.remove('active');
    if (archView) archView.classList.add('hidden');
    if (distView) distView.classList.remove('hidden');
    
    if (sidebarArchConfig) sidebarArchConfig.classList.add('hidden');
    if (sidebarArchStats) sidebarArchStats.classList.add('hidden');
    if (sidebarArchTips) sidebarArchTips.classList.add('hidden');
    if (sidebarDistConfig) sidebarDistConfig.classList.remove('hidden');
    if (sidebarDistStats) sidebarDistStats.classList.remove('hidden');
    
    distState.activeTab = 'distributed';
    updateDistributedView();
  } else {
    // Default route: /model-architecture or / or anything else
    archTabBtn.classList.add('active');
    distTabBtn.classList.remove('active');
    if (archView) archView.classList.remove('hidden');
    if (distView) distView.classList.add('hidden');
    
    if (sidebarArchConfig) sidebarArchConfig.classList.remove('hidden');
    if (sidebarArchStats) sidebarArchStats.classList.remove('hidden');
    if (sidebarArchTips) sidebarArchTips.classList.remove('hidden');
    if (sidebarDistConfig) sidebarDistConfig.classList.add('hidden');
    if (sidebarDistStats) sidebarDistStats.classList.add('hidden');
    
    distState.activeTab = 'architecture';
  }
}

// Tab Switching
function initTabSwitching() {
  const archTabBtn = document.getElementById('tab-btn-architecture');
  const distTabBtn = document.getElementById('tab-btn-distributed');
  
  if (archTabBtn && distTabBtn) {
    archTabBtn.addEventListener('click', () => {
      history.pushState(null, '', '/model-architecture');
      handleRoute();
    });
    
    distTabBtn.addEventListener('click', () => {
      history.pushState(null, '', '/distributed-training');
      handleRoute();
    });
  }

  // Handle popstate for back/forward navigation
  window.addEventListener('popstate', handleRoute);

  // Initial route handling
  handleRoute();
}

// Initialize App
window.addEventListener('DOMContentLoaded', () => {
  setupListeners();
  updateModelCalculations();
});
