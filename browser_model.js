// PyTorch stores LSTM gates in input, forget, candidate, output order.
function forecastBrowser(history, weights) {
  const hidden = new Float64Array(32), cell = new Float64Array(32);
  const gates = new Float64Array(128);
  const sigmoid = v => 1 / (1 + Math.exp(-v));
  for (const reading of history) {
    const input = (reading - weights.center) / weights.scale;
    for (let i = 0; i < 128; ++i) {
      let sum = weights['memory.bias_ih_l0'][i] + weights['memory.bias_hh_l0'][i]
              + weights['memory.weight_ih_l0'][i][0] * input;
      const row = weights['memory.weight_hh_l0'][i];
      for (let j = 0; j < 32; ++j) sum += row[j] * hidden[j];
      gates[i] = sum;
    }
    for (let i = 0; i < 32; ++i) {
      cell[i] = sigmoid(gates[i + 32]) * cell[i] + sigmoid(gates[i]) * Math.tanh(gates[i + 64]);
      hidden[i] = sigmoid(gates[i + 96]) * Math.tanh(cell[i]);
    }
  }
  const change = hidden.reduce((sum, h, i) => sum + weights['output.weight'][0][i] * h,
                               weights['output.bias'][0]);
  return history[7] + weights.scale * change;
}
if (typeof module !== 'undefined') module.exports = forecastBrowser;
