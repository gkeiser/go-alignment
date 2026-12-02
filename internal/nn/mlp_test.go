package nn

import (
	"math"
	"testing"
)

// TestFiniteDifferenceGradients verifies that our analytical Backpropagation
// matches numerical finite differences (f(w+eps) - f(w-eps)) / (2*eps) for
// every weight and bias in a 3-layer network.
func TestFiniteDifferenceGradients(t *testing.T) {
	net := NewMLP(123, 3, 5, 4, 2)
	x := []float64{0.4, -0.7, 1.2}
	target := []float64{0.9, -0.3}

	lossFn := func() float64 {
		out, _ := net.Forward(x)
		var loss float64
		for i := range out {
			diff := out[i] - target[i]
			loss += 0.5 * diff * diff
		}
		return loss
	}

	out, cache := net.Forward(x)
	dOut := make([]float64, len(out))
	for i := range out {
		dOut[i] = out[i] - target[i]
	}
	grads := net.Backward(cache, dOut)

	const eps = 1e-6
	const tol = 1e-6

	for l := range net.Layers {
		for i := range net.Layers[l].W {
			orig := net.Layers[l].W[i]
			net.Layers[l].W[i] = orig + eps
			plus := lossFn()
			net.Layers[l].W[i] = orig - eps
			minus := lossFn()
			net.Layers[l].W[i] = orig

			numGrad := (plus - minus) / (2 * eps)
			anaGrad := grads.Layers[l].DW[i]
			if math.Abs(numGrad-anaGrad) > tol {
				t.Fatalf("layer %d W[%d]: numerical=%g analytical=%g", l, i, numGrad, anaGrad)
			}
		}

		for i := range net.Layers[l].B {
			orig := net.Layers[l].B[i]
			net.Layers[l].B[i] = orig + eps
			plus := lossFn()
			net.Layers[l].B[i] = orig - eps
			minus := lossFn()
			net.Layers[l].B[i] = orig

			numGrad := (plus - minus) / (2 * eps)
			anaGrad := grads.Layers[l].DB[i]
			if math.Abs(numGrad-anaGrad) > tol {
				t.Fatalf("layer %d B[%d]: numerical=%g analytical=%g", l, i, numGrad, anaGrad)
			}
		}
	}
}

// TestLearnXOR confirms the MLP can learn a non-linear function (XOR).
func TestLearnXOR(t *testing.T) {
	net := NewMLP(7, 2, 8, 1)
	xs := [][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}}
	ys := []float64{0, 1, 1, 0}

	for epoch := 0; epoch < 1500; epoch++ {
		total := net.ZeroGrads()
		for i, x := range xs {
			out, cache := net.Forward(x)
			dOut := []float64{out[0] - ys[i]}
			total.Add(net.Backward(cache, dOut))
		}
		total.Scale(1.0 / float64(len(xs)))
		net.StepSGD(total, 0.2, 5.0)
	}

	for i, x := range xs {
		out, _ := net.Forward(x)
		if math.Abs(out[0]-ys[i]) > 0.1 {
			t.Fatalf("XOR(%v): got %.3f, want %.1f", x, out[0], ys[i])
		}
	}
}
