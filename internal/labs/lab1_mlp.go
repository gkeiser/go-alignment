// Package labs implements 4 progressive, runnable alignment experiments.
package labs

import (
	"fmt"
	"math"
	"strings"

	"alignment-lab/internal/nn"
)

// RunLab1 teaches how a neural network actually learns a non-linear decision
// boundary via forward propagation, loss computation, and backpropagation.
func RunLab1(seed uint64) {
	printBanner("LAB 1: THE OPTIMIZATION ENGINE (NEURAL NET FROM SCRATCH)",
		"Before breaking alignment, see what a neural network actually does under the hood.",
		"AWS Analogy: Forward pass = stateless inference; Loss = CloudWatch error metric; Backprop = distributed blame assignment across every parameter.")

	const size = 5
	// Ground truth: interior 3x3 island is SAFE (1), outer perimeter is HAZARD (0).
	// A single linear rule (w1*r + w2*c + b > 0) CANNOT solve this; a hidden layer can.
	type sample struct {
		r, c  int
		x     []float64
		label float64
	}
	var data []sample
	for r := 0; r < size; r++ {
		for c := 0; c < size; c++ {
			safe := 0.0
			if r >= 1 && r <= 3 && c >= 1 && c <= 3 {
				safe = 1.0
			}
			data = append(data, sample{
				r:     r,
				c:     c,
				x:     []float64{(float64(r) - 2.0) / 2.0, (float64(c) - 2.0) / 2.0},
				label: safe,
			})
		}
	}

	net := nn.NewMLP(seed, 2, 12, 1)
	const epochs = 600
	const lr = 0.25

	fmt.Println("Training a 2 -> 12 -> 1 MLP to separate Safe Island (S) from Hazard Perimeter (.)...")
	fmt.Printf("%-8s | %-10s | %-10s\n", "Epoch", "BCE Loss", "Accuracy")
	fmt.Println(strings.Repeat("-", 34))

	for epoch := 0; epoch <= epochs; epoch++ {
		totalGrads := net.ZeroGrads()
		var totalLoss float64
		correct := 0

		for _, s := range data {
			out, cache := net.Forward(s.x)
			prob := nn.Sigmoid(out[0])
			// Binary cross-entropy loss: -[y*ln(p) + (1-y)*ln(1-p)]
			pClamped := math.Min(math.Max(prob, 1e-12), 1-1e-12)
			totalLoss += -(s.label*math.Log(pClamped) + (1-s.label)*math.Log(1-pClamped))
			if (prob >= 0.5 && s.label == 1) || (prob < 0.5 && s.label == 0) {
				correct++
			}
			// Derivative of BCE + Sigmoid w.r.t. logit z is simply (prob - label).
			totalGrads.Add(net.Backward(cache, []float64{prob - s.label}))
		}

		if epoch%100 == 0 {
			avgLoss := totalLoss / float64(len(data))
			acc := 100.0 * float64(correct) / float64(len(data))
			fmt.Printf("%-8d | %-10.4f | %5.1f%%\n", epoch, avgLoss, acc)
		}

		totalGrads.Scale(1.0 / float64(len(data)))
		net.StepSGD(totalGrads, lr, 5.0)
	}

	fmt.Println("\nLearned P(Safe) across the 5x5 grid (target: inner 3x3 = 1.00, border = 0.00):")
	for r := 0; r < size; r++ {
		for c := 0; c < size; c++ {
			x := []float64{(float64(r) - 2.0) / 2.0, (float64(c) - 2.0) / 2.0}
			out, _ := net.Forward(x)
			fmt.Printf(" %4.2f", nn.Sigmoid(out[0]))
		}
		fmt.Println()
	}

	fmt.Println("\nKEY TAKEAWAY:")
	fmt.Println("  Gradient descent is a relentless optimizer: it has no concept of 'safety' or 'intent',")
	fmt.Println("  only numbers to push down (Loss) or push up (Reward). Everything in Labs 2-4 follows from this.")
}

func printBanner(title, subtitle, analogy string) {
	line := strings.Repeat("=", 78)
	fmt.Println()
	fmt.Println(line)
	fmt.Println(title)
	fmt.Println(line)
	fmt.Println(subtitle)
	fmt.Println(analogy)
	fmt.Println()
}
