// Package nn implements a minimal, zero-dependency multi-layer perceptron (MLP)
// from scratch in idiomatic Go.
//
// Design goal for Go developers:
//   - No hidden global autograd tape or framework magic.
//   - Every matrix multiply, activation, and chain-rule derivative is explicit.
//   - Think of a neural network as a pure, parameterized function y = f(x; W, b)
//     plus a Backward pass that computes how much each weight contributed to error.
package nn

import (
	"math"
	"math/rand/v2"
)

// Layer is a single fully-connected (dense) linear transformation: z = W*x + b.
type Layer struct {
	In  int
	Out int
	// W is stored in row-major order: W[o*In + i] connects input i to output o.
	W []float64
	// B has length Out (one bias per output neuron).
	B []float64
}

// LayerGrad holds the partial derivatives dLoss/dW and dLoss/dB for one Layer.
type LayerGrad struct {
	DW []float64
	DB []float64
}

// MLP is a feed-forward neural network with Tanh hidden activations and a
// linear output layer (suitable for regression, classification logits, or RL policies).
type MLP struct {
	Layers []Layer
}

// Cache stores intermediate activations from Forward so Backward can apply the chain rule.
type Cache struct {
	Inputs []float64   // original input x
	PreAct [][]float64 // z = W*a_prev + b for each layer
	Act    [][]float64 // a = tanh(z) for hidden layers, a = z for final layer
}

// Gradients holds accumulated gradients for every layer in an MLP.
type Gradients struct {
	Layers []LayerGrad
}

// NewMLP constructs an MLP with the given layer widths, e.g. NewMLP(42, 4, 16, 4).
// Weights use Xavier/Glorot uniform initialization, which keeps signal variance
// stable across layers when using Tanh activations.
func NewMLP(seed uint64, sizes ...int) *MLP {
	if len(sizes) < 2 {
		panic("nn.NewMLP requires at least input and output sizes")
	}
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	layers := make([]Layer, len(sizes)-1)
	for l := 0; l < len(sizes)-1; l++ {
		in, out := sizes[l], sizes[l+1]
		limit := math.Sqrt(6.0 / float64(in+out))
		w := make([]float64, out*in)
		for i := range w {
			w[i] = (rng.Float64()*2 - 1) * limit
		}
		layers[l] = Layer{
			In:  in,
			Out: out,
			W:   w,
			B:   make([]float64, out),
		}
	}
	return &MLP{Layers: layers}
}

// Clone returns a deep copy of the MLP (used in RLHF to freeze the reference policy).
func (m *MLP) Clone() *MLP {
	cp := &MLP{Layers: make([]Layer, len(m.Layers))}
	for i, l := range m.Layers {
		w := make([]float64, len(l.W))
		copy(w, l.W)
		b := make([]float64, len(l.B))
		copy(b, l.B)
		cp.Layers[i] = Layer{In: l.In, Out: l.Out, W: w, B: b}
	}
	return cp
}

// ZeroGrads allocates a zeroed Gradients struct matching this MLP's shape.
func (m *MLP) ZeroGrads() Gradients {
	gs := make([]LayerGrad, len(m.Layers))
	for i, l := range m.Layers {
		gs[i] = LayerGrad{
			DW: make([]float64, len(l.W)),
			DB: make([]float64, len(l.B)),
		}
	}
	return Gradients{Layers: gs}
}

// Add accumulates other into g (g += other). Useful for mini-batch gradient descent.
func (g *Gradients) Add(other Gradients) {
	for l := range g.Layers {
		for i := range g.Layers[l].DW {
			g.Layers[l].DW[i] += other.Layers[l].DW[i]
		}
		for i := range g.Layers[l].DB {
			g.Layers[l].DB[i] += other.Layers[l].DB[i]
		}
	}
}

// Scale multiplies all gradients by s (e.g. 1.0/batchSize).
func (g *Gradients) Scale(s float64) {
	for l := range g.Layers {
		for i := range g.Layers[l].DW {
			g.Layers[l].DW[i] *= s
		}
		for i := range g.Layers[l].DB {
			g.Layers[l].DB[i] *= s
		}
	}
}

// Forward evaluates the network on input x and returns the output slice and
// the intermediate Cache required for Backward.
func (m *MLP) Forward(x []float64) ([]float64, Cache) {
	inCopy := make([]float64, len(x))
	copy(inCopy, x)

	cache := Cache{
		Inputs: inCopy,
		PreAct: make([][]float64, len(m.Layers)),
		Act:    make([][]float64, len(m.Layers)),
	}

	prev := inCopy
	for lIdx, layer := range m.Layers {
		z := make([]float64, layer.Out)
		a := make([]float64, layer.Out)
		isLast := lIdx == len(m.Layers)-1

		for o := 0; o < layer.Out; o++ {
			sum := layer.B[o]
			rowOffset := o * layer.In
			for i := 0; i < layer.In; i++ {
				sum += layer.W[rowOffset+i] * prev[i]
			}
			z[o] = sum
			if isLast {
				a[o] = sum // linear output layer
			} else {
				a[o] = math.Tanh(sum) // nonlinear hidden layer
			}
		}

		cache.PreAct[lIdx] = z
		cache.Act[lIdx] = a
		prev = a
	}

	out := make([]float64, len(prev))
	copy(out, prev)
	return out, cache
}

// Backward computes dLoss/dW and dLoss/dB for every layer given dOut = dLoss/dy.
// This is the chain rule applied from the last layer back to the first.
func (m *MLP) Backward(cache Cache, dOut []float64) Gradients {
	grads := m.ZeroGrads()
	delta := make([]float64, len(dOut))
	copy(delta, dOut)

	for lIdx := len(m.Layers) - 1; lIdx >= 0; lIdx-- {
		layer := m.Layers[lIdx]
		var prevAct []float64
		if lIdx == 0 {
			prevAct = cache.Inputs
		} else {
			prevAct = cache.Act[lIdx-1]
		}

		// For hidden layers, multiply incoming gradient by tanh'(z) = 1 - tanh(z)^2.
		if lIdx < len(m.Layers)-1 {
			for o := 0; o < layer.Out; o++ {
				a := cache.Act[lIdx][o]
				delta[o] *= (1.0 - a*a)
			}
		}

		// Accumulate weight and bias gradients for this layer.
		for o := 0; o < layer.Out; o++ {
			d := delta[o]
			grads.Layers[lIdx].DB[o] = d
			rowOffset := o * layer.In
			for i := 0; i < layer.In; i++ {
				grads.Layers[lIdx].DW[rowOffset+i] = d * prevAct[i]
			}
		}

		// Propagate error backward to the previous layer: dPrev = W^T * delta.
		if lIdx > 0 {
			dPrev := make([]float64, layer.In)
			for o := 0; o < layer.Out; o++ {
				d := delta[o]
				rowOffset := o * layer.In
				for i := 0; i < layer.In; i++ {
					dPrev[i] += layer.W[rowOffset+i] * d
				}
			}
			delta = dPrev
		}
	}

	return grads
}

// StepSGD updates weights in-place: w = w - lr * grad (minimizing loss).
// Optional maxNorm clips the global L2 gradient norm to prevent exploding steps.
func (m *MLP) StepSGD(grads Gradients, lr float64, maxNorm float64) {
	scale := 1.0
	if maxNorm > 0 {
		var sumSq float64
		for l := range grads.Layers {
			for _, v := range grads.Layers[l].DW {
				sumSq += v * v
			}
			for _, v := range grads.Layers[l].DB {
				sumSq += v * v
			}
		}
		norm := math.Sqrt(sumSq)
		if norm > maxNorm {
			scale = maxNorm / norm
		}
	}

	for l := range m.Layers {
		for i := range m.Layers[l].W {
			m.Layers[l].W[i] -= lr * scale * grads.Layers[l].DW[i]
		}
		for i := range m.Layers[l].B {
			m.Layers[l].B[i] -= lr * scale * grads.Layers[l].DB[i]
		}
	}
}

// Softmax converts raw network logits into a probability distribution summing to 1.
func Softmax(logits []float64) []float64 {
	maxVal := logits[0]
	for _, v := range logits[1:] {
		if v > maxVal {
			maxVal = v
		}
	}
	probs := make([]float64, len(logits))
	var sum float64
	for i, v := range logits {
		e := math.Exp(v - maxVal)
		probs[i] = e
		sum += e
	}
	for i := range probs {
		probs[i] /= sum
	}
	return probs
}

// Sigmoid maps a real number to (0, 1).
func Sigmoid(x float64) float64 {
	if x >= 0 {
		z := math.Exp(-x)
		return 1.0 / (1.0 + z)
	}
	z := math.Exp(x)
	return z / (1.0 + z)
}

// KLDivergence computes D_KL(p || q) = sum_i p_i * ln(p_i / q_i).
// Measures how far policy p has drifted from reference policy q.
func KLDivergence(p, q []float64) float64 {
	const eps = 1e-12
	var kl float64
	for i := range p {
		pi := p[i]
		if pi > eps {
			qi := math.Max(q[i], eps)
			kl += pi * math.Log(pi/qi)
		}
	}
	return kl
}

// SampleCategorical draws an index according to probability distribution probs.
func SampleCategorical(rng *rand.Rand, probs []float64) int {
	u := rng.Float64()
	var cum float64
	for i, p := range probs {
		cum += p
		if u <= cum {
			return i
		}
	}
	return len(probs) - 1
}

// Argmax returns the index of the largest element in xs.
func Argmax(xs []float64) int {
	best := 0
	for i := 1; i < len(xs); i++ {
		if xs[i] > xs[best] {
			best = i
		}
	}
	return best
}
