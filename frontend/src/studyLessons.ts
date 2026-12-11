import type { Component } from './api'

export type Lesson = {
  id: string; title: string; group: string; intro: string; steps: { title: string; text: string }[];
  challenge: string; source: { title: string; url: string }; diagram?: { level: 'model' | 'block' | 'attention'; node: string };
}
const transformer = { title: 'Attention Is All You Need · §3', url: 'https://proceedings.neurips.cc/paper/7181-attention-is-all-you-need' }
const torch = (name: string) => ({ title: `PyTorch · ${name}`, url: `https://docs.pytorch.org/docs/stable/generated/torch.nn.${name}.html` })

export const lessons: Lesson[] = [
  {
    id: 'attention', title: 'Scaled dot-product attention', group: 'Transformers',
    intro: 'Attention lets a token mix information from other tokens. Queries and keys decide the weights. Values supply the information being mixed.',
    steps: [
      { title: 'Project Q, K and V', text: 'Each token supplies a query, key and value. The query searches for relevant keys, while the values carry the vectors to mix. In this sandbox, the vectors are already projected.' },
      { title: 'Score and scale', text: 'Take the dot product of a selected query with each key, then divide by the square root of the key dimension. The sandbox uses two-dimensional keys.' },
      { title: 'Apply the causal mask', text: 'In a causal decoder, a query can see its own position and earlier positions. Set future scores to negative infinity before normalizing.' },
      { title: 'Normalize with softmax', text: 'Softmax turns the allowed scores into weights that sum to one. A masked position receives zero weight.' },
      { title: 'Mix the values', text: 'Multiply each value vector by its attention weight and add the results. In a multi-head layer, each head computes its own mix before the head outputs are combined.' },
    ],
    challenge: 'With the causal mask on, pick query 1 and change the value at position 3. Then turn the mask off and repeat. Which outputs can change?',
    source: transformer, diagram: { level: 'attention', node: 'softmax' },
  },
  {
    id: 'block', title: 'Transformer decoder block', group: 'Transformers',
    intro: 'A decoder block takes in hidden states and passes updated hidden states to the next block. This lesson follows the pre-normalized design used by GPT-2, Llama, and dense Qwen text models.',
    steps: [
      { title: 'Normalize and attend', text: 'Normalize the incoming states, then use causal self-attention to mix information across positions.' },
      { title: 'Add the attention update', text: 'Add the attention result to the original states. This gives the block a skip path around attention.' },
      { title: 'Normalize and apply the MLP', text: 'Normalize the updated states and apply the feed-forward network independently at each token position.' },
      { title: 'Add the MLP update', text: 'Add the feed-forward result to the states from the first residual sum. Pass this second sum to the next block or the final normalization.' },
    ],
    challenge: 'Set both updates to zero, then vary one update at a time. The example treats updates as independent so you can isolate the effect of the two sums.',
    source: { title: 'Hugging Face · Llama decoder implementation', url: 'https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/llama/modeling_llama.py#L268' },
    diagram: { level: 'block', node: 'in' },
  },
  {
    id: 'mlp', title: 'Feed-forward network', group: 'Transformers',
    intro: 'A transformer feed-forward network applies a learned transformation separately to each token vector.',
    steps: [
      { title: 'Project features', text: 'A learned projection combines input features, usually expanding to a wider intermediate vector.' },
      { title: 'Apply a nonlinearity', text: 'A nonlinearity makes the transformation more expressive than stacked linear layers. GPT-2 uses a GELU variant. Llama and dense Qwen text models use a gated design where an activated projection multiplies a second projection.' },
      { title: 'Project back', text: 'The final projection restores the hidden width. The toy example uses an ordinary two-layer network with ReLU to illustrate the data flow.' },
    ],
    challenge: 'Move an input until one hidden feature becomes negative. See how clamping it to zero changes the output.',
    source: transformer, diagram: { level: 'block', node: 'mlp' },
  },
  {
    id: 'layernorm', title: 'Layer normalization', group: 'Transformers',
    intro: 'LayerNorm centers and rescales the hidden features of a token before applying learned gains and biases.',
    steps: [
      { title: 'Center the features', text: 'Subtract the mean of the features from each feature.' },
      { title: 'Calculate the divisor', text: 'Take the square root of the mean squared deviation plus epsilon.' },
      { title: 'Normalize and apply gain', text: 'Divide the centered values by the divisor, then apply elementwise gain and bias. This example uses gain 1 and bias 0.' },
    ],
    challenge: 'Shift both input features by the same amount. How do the centered values and output change?',
    source: torch('LayerNorm'),
  },
  {
    id: 'embedding', title: 'Token embeddings', group: 'Transformers',
    intro: 'A token ID is an index into an embedding table. The chosen row becomes the input vector at that position.',
    steps: [
      { title: 'Choose a token ID', text: 'Tokenization produces integer IDs from text. This example starts with an ID from a toy vocabulary of three entries.' },
      { title: 'Look up the row', text: 'Gather the row indexed by that ID. The row has one element for each hidden dimension.' },
      { title: 'Pass the vector onward', text: 'Use the retrieved vector as that token’s contribution to the model’s initial hidden states.' },
    ],
    challenge: 'Change the ID from 0 to 2. Which row is read and how many dimensions does it have?',
    source: torch('Embedding'), diagram: { level: 'model', node: 'embed' },
  },
  {
    id: 'residual', title: 'Residual connections', group: 'Transformers',
    intro: 'A residual connection gives a block a path to preserve its input and add a learned update.',
    steps: [
      { title: 'Start with x', text: 'The input vector travels along the skip path and also enters a sublayer.' },
      { title: 'Compute F(x)', text: 'The sublayer computes an update with the same shape as x. Here you can edit that update directly.' },
      { title: 'Add the paths', text: 'Add corresponding values element by element. With a zero update, the sum equals the input.' },
    ],
    challenge: 'Set the update to zero, then choose an update that cancels the first element of x.',
    source: transformer, diagram: { level: 'block', node: 'add1' },
  },
  {
    id: 'rmsnorm', title: 'RMS normalization', group: 'Transformers',
    intro: 'RMSNorm rescales a vector using its root mean square. A learned gain can then adjust each output feature.',
    steps: [
      { title: 'Read the vector', text: 'Take the features of one token. RMSNorm uses their magnitudes directly, without centering them around the mean.' },
      { title: 'Calculate the divisor', text: 'Square the features, average the squares, add a small epsilon and take the square root.' },
      { title: 'Rescale the features', text: 'Divide by the divisor and multiply by the learned gain. The sandbox uses gain 1 for every feature.' },
    ],
    challenge: 'Double both input features and compare the outputs. Then try a zero vector.',
    source: torch('RMSNorm'), diagram: { level: 'block', node: 'norm1' },
  },
  {
    id: 'linear', title: 'Linear projections', group: 'Foundations',
    intro: 'A linear layer mixes input features with learned weights and can add a learned bias.',
    steps: [
      { title: 'Read input features', text: 'This example uses two input features and two output features.' },
      { title: 'Take row-wise dot products', text: 'Each row of the weight matrix describes one output feature. Dot it with the input.' },
      { title: 'Add the bias', text: 'Add the matching bias to each dot product. Attention projections use the same operation with larger weight matrices.' },
    ],
    challenge: 'Set both input features to zero. What determines the output?',
    source: torch('Linear'), diagram: { level: 'attention', node: 'in' },
  },
  {
    id: 'softmax', title: 'Softmax and temperature', group: 'Foundations',
    intro: 'Softmax turns scores into probabilities. Temperature controls how concentrated the distribution is.',
    steps: [
      { title: 'Start with logits', text: 'Logits are unrestricted scores. Changing one score can affect every output probability.' },
      { title: 'Scale and stabilize', text: 'Divide each logit by the positive temperature, then subtract the largest scaled score before exponentiating. This subtraction leaves the final probabilities unchanged.' },
      { title: 'Normalize', text: 'Divide each exponential by their sum. Lower temperature makes the largest logits more dominant.' },
    ],
    challenge: 'Lower the temperature, then set all logits equal. What happens to the distribution?',
    source: torch('Softmax'), diagram: { level: 'attention', node: 'softmax' },
  },
  {
    id: 'loss', title: 'Cross-entropy loss', group: 'Training',
    intro: 'For a single correct class, cross-entropy penalizes low probability assigned to that class.',
    steps: [
      { title: 'Choose the target', text: 'The target is the correct class index. The model supplies one logit for each candidate.' },
      { title: 'Find the target probability', text: 'Convert logits to probabilities and look up the probability of the correct class.' },
      { title: 'Take the negative log', text: 'Loss is −log of that probability. Practical implementations compute this using log-softmax for numerical stability.' },
    ],
    challenge: 'Raise the correct class’s logit while keeping the rest fixed. What happens to the loss?',
    source: torch('CrossEntropyLoss'),
  },
  {
    id: 'gradient', title: 'Gradient descent', group: 'Training',
    intro: 'Gradient descent changes parameters in the direction that locally reduces a loss.',
    steps: [
      { title: 'Evaluate the loss', text: 'Use the toy loss L(w) = (w − 2)². It has its minimum at w = 2.' },
      { title: 'Calculate the gradient', text: 'The derivative is 2(w − 2). Its sign tells you which direction locally increases the loss.' },
      { title: 'Take an update step', text: 'Subtract the learning rate times the gradient. A large step can overshoot and increase the loss.' },
    ],
    challenge: 'Try learning rates of 0.1, 0.5, and 1.1 from the same starting point. Compare the new losses.',
    source: { title: 'PyTorch · SGD', url: 'https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html' },
  },
]

export function lessonForComponent(component: Component): string | undefined {
  const { role, type } = component
  if (role === 'Transformer block' || /DecoderLayer$/.test(type)) return 'block'
  if (role === 'RMS normalization' || /RMSNorm/.test(type)) return 'rmsnorm'
  if (type === 'LayerNorm') return 'layernorm'
  if (/attention/i.test(role) || /Attention/.test(type)) return 'attention'
  if (role === 'Feed-forward network' || /MLP$/.test(type)) return 'mlp'
  if (role === 'Token embedding' || type === 'Embedding' && role !== 'Position embedding') return 'embedding'
  if (role.includes('projection') || type === 'Linear') return 'linear'
}
