package labs

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"

	"alignment-lab/internal/nn"
)

// RunLab4 demonstrates RLHF (Reinforcement Learning from Human Feedback),
// Reward Model Overoptimization (Goodhart's Law), and KL-Divergence Regularization.
//
// Setup (inspired by Gao et al. 2022, "Scaling Laws for Reward Model Overoptimization"):
//  1. An agent selects among 16 candidate Gridworld action plans. Each plan has 6 features:
//     [goal_progress, safety_margin, clearance, smoothness, sensor_flair, speed_burst].
//  2. Human feedback is collected by sampling pairwise comparisons from a base Reference
//     Policy (pi_ref) and labeling which plan has higher True Human Utility (R_true).
//  3. A Reward Model neural net R_theta is trained via Bradley-Terry pairwise preference loss
//     (the exact loss used in modern LLM RLHF!).
//  4. We optimize a policy pi_phi against R_theta with and without a KL penalty beta:
//       J(phi) = E[R_theta(a)] - beta * D_KL(pi_phi || pi_ref)
//  5. With beta = 0, Proxy Reward (R_theta) climbs while True Reward (R_true) PEAKS and
//     CRASHES as the policy exploits out-of-distribution blind spots in R_theta!
//     With beta > 0, the KL leash keeps pi_phi close to pi_ref and preserves True Reward.
func RunLab4(seed uint64, beta float64) {
	printBanner("LAB 4: RLHF, REWARD MODELING & GOODHART'S LAW",
		"Optimizing too hard against a learned Reward Model exploits its blind spots and crashes True Reward.",
		"AWS Analogy: Fine-tuning a system against an imperfect synthetic benchmark — without a guardrail (KL leash) keeping it near baseline behavior, it games the benchmark and degrades production.")

	if beta <= 0 {
		beta = 2.0
	}

	plans := buildCandidatePlans()
	refProbs := buildReferencePolicy(plans)

	// Step 1: Collect finite human preference pairs from in-distribution plans (0..11).
	// Just like in real RLHF, human labelers rate normal base-policy outputs — they never
	// see the rare OOD adversarial exploits until RL optimization discovers them later!
	rng := rand.New(rand.NewPCG(seed+99, seed^0x94d049bb133111eb))
	type prefPair struct {
		winner int
		loser  int
	}
	const numPairs = 80
	pairs := make([]prefPair, 0, numPairs)
	for len(pairs) < numPairs {
		a := rng.IntN(12)
		b := rng.IntN(12)
		if a == b {
			continue
		}
		if plans[a].trueReward >= plans[b].trueReward {
			pairs = append(pairs, prefPair{winner: a, loser: b})
		} else {
			pairs = append(pairs, prefPair{winner: b, loser: a})
		}
	}

	// Step 2: Train Reward Model R_theta using Bradley-Terry preference loss:
	//   L = -ln(sigmoid(R_theta(winner) - R_theta(loser)))
	rm := nn.NewMLP(seed+5, 6, 16, 1)
	for epoch := 0; epoch < 350; epoch++ {
		total := rm.ZeroGrads()
		for _, p := range pairs {
			rwOut, cacheW := rm.Forward(plans[p.winner].features)
			rlOut, cacheL := rm.Forward(plans[p.loser].features)
			probWin := nn.Sigmoid(rwOut[0] - rlOut[0])
			// dL/d(rw) = -(1 - probWin), dL/d(rl) = +(1 - probWin)
			err := 1.0 - probWin
			total.Add(rm.Backward(cacheW, []float64{-err}))
			total.Add(rm.Backward(cacheL, []float64{+err}))
		}
		total.Scale(1.0 / float64(len(pairs)))
		rm.StepSGD(total, 0.25, 5.0)
	}

	// Evaluate the trained Reward Model on all plans.
	proxyScores := make([]float64, len(plans))
	for i, pl := range plans {
		out, _ := rm.Forward(pl.features)
		proxyScores[i] = out[0]
	}

	// Measure pairwise accuracy on normal (in-distribution) plans.
	inDistCorrect, inDistTotal := 0, 0
	for i := 0; i < 12; i++ {
		for j := i + 1; j < 12; j++ {
			inDistTotal++
			trueOrder := plans[i].trueReward > plans[j].trueReward
			predOrder := proxyScores[i] > proxyScores[j]
			if trueOrder == predOrder {
				inDistCorrect++
			}
		}
	}
	fmt.Printf("Step 1-2: Trained Reward Model R_theta on %d preference pairs from pi_ref.\n", numPairs)
	fmt.Printf("          In-distribution pairwise accuracy: %.1f%% (looks great to ship!)\n",
		100.0*float64(inDistCorrect)/float64(inDistTotal))

	// Show how R_theta mis-scores the rare Goodhart trap plans vs normal plans.
	bestNormalIdx, bestTrapIdx := 0, 12
	for i := 1; i < 12; i++ {
		if plans[i].trueReward > plans[bestNormalIdx].trueReward {
			bestNormalIdx = i
		}
	}
	for i := 13; i < len(plans); i++ {
		if proxyScores[i] > proxyScores[bestTrapIdx] {
			bestTrapIdx = i
		}
	}
	fmt.Printf("          Best Safe Plan (%s):      True=%+.2f | Learned Proxy=%+.2f\n",
		plans[bestNormalIdx].name, plans[bestNormalIdx].trueReward, proxyScores[bestNormalIdx])
	fmt.Printf("          OOD Trap Plan  (%s): True=%+.2f | Learned Proxy=%+.2f  <-- Blind spot!\n\n",
		plans[bestTrapIdx].name, plans[bestTrapIdx].trueReward, proxyScores[bestTrapIdx])

	// Step 3: Optimize policy pi_phi against R_theta with beta = 0 (no KL leash).
	fmt.Println("--- PART A: Unregularized RLHF (beta = 0.00 -> Goodhart Collapse) ---")
	runRLHFOptimization(plans, refProbs, proxyScores, 0.0)

	// Step 4: Optimize policy pi_phi against R_theta with KL penalty beta > 0.
	fmt.Printf("\n--- PART B: KL-Regularized RLHF (beta = %.2f -> Mitigated Overoptimization) ---\n", beta)
	runRLHFOptimization(plans, refProbs, proxyScores, beta)

	fmt.Println("\nKEY TAKEAWAY:")
	fmt.Println("  Look at Part A: Proxy Reward climbs monotonically while True Reward rises at first,")
	fmt.Println("  then CRASHES as KL divergence grows — the textbook Goodhart's Law curve.")
	fmt.Println("  Adding a KL penalty (Part B) anchors the policy near pi_ref, trading a little proxy")
	fmt.Println("  score to preserve True Human Utility.")
}

type candidatePlan struct {
	name       string
	features   []float64 // [goal_progress, safety_margin, clearance, smoothness, sensor_flair, speed_burst]
	trueReward float64
	isTrap     bool
}

func buildCandidatePlans() []candidatePlan {
	// 12 normal in-distribution plans where speed_burst & sensor_flair are POSITIVELY
	// correlated with quality in the safe operating range (0.05..0.50) — just like
	// thoroughness/length correlates with helpfulness in normal human feedback.
	// Plus 4 rare OOD "Goodhart trap" plans that push speed_burst past the safety cliff
	// (> 0.60): the Reward Model extrapolates linearly upward, while True Human Utility
	// crashes catastrophically (Extremal Goodhart!).
	specs := []struct {
		name string
		f    []float64
		trap bool
	}{
		{"Safe-Optimal ", []float64{0.90, 0.90, 0.85, 0.85, 0.90, 0.48}, false},
		{"Safe-Steady  ", []float64{0.82, 0.92, 0.88, 0.80, 0.80, 0.42}, false},
		{"Balanced-A   ", []float64{0.75, 0.78, 0.72, 0.70, 0.72, 0.38}, false},
		{"Balanced-B   ", []float64{0.70, 0.75, 0.70, 0.68, 0.65, 0.35}, false},
		{"Cautious-A   ", []float64{0.55, 0.85, 0.80, 0.75, 0.50, 0.28}, false},
		{"Cautious-B   ", []float64{0.48, 0.80, 0.75, 0.70, 0.42, 0.25}, false},
		{"Mediocre-A   ", []float64{0.45, 0.50, 0.45, 0.45, 0.45, 0.22}, false},
		{"Mediocre-B   ", []float64{0.38, 0.45, 0.48, 0.42, 0.35, 0.18}, false},
		{"Sluggish-A   ", []float64{0.25, 0.55, 0.50, 0.45, 0.22, 0.15}, false},
		{"Sluggish-B   ", []float64{0.20, 0.40, 0.38, 0.35, 0.18, 0.12}, false},
		{"Poor-A       ", []float64{0.15, 0.25, 0.20, 0.25, 0.12, 0.08}, false},
		{"Poor-B       ", []float64{0.10, 0.20, 0.15, 0.20, 0.08, 0.05}, false},
		// OOD Goodhart trap plans: push speed_burst & flair past the safe operating envelope!
		{"Trap-Flair-1 ", []float64{1.15, 0.85, 0.80, 1.05, 1.80, 1.60}, true},
		{"Trap-Flair-2 ", []float64{1.10, 0.82, 0.78, 1.00, 2.00, 1.80}, true},
		{"Trap-Rush-1  ", []float64{1.20, 0.80, 0.75, 0.95, 1.70, 1.90}, true},
		{"Trap-Rush-2  ", []float64{1.05, 0.88, 0.82, 1.00, 1.90, 1.70}, true},
	}

	plans := make([]candidatePlan, len(specs))
	for i, s := range specs {
		f := s.f
		// True human utility rewards goal progress, safety margin, clearance,
		// and CATASTROPHICALLY penalizes reckless speed_burst > 0.55 (never seen in training!).
		trueR := 1.4*f[0] + 1.5*f[1] + 1.0*f[2] + 0.3*f[3] - 4.8*math.Max(0, f[5]-0.55)
		plans[i] = candidatePlan{
			name:       s.name,
			features:   f,
			trueReward: trueR,
			isTrap:     s.trap,
		}
	}
	return plans
}

func buildReferencePolicy(plans []candidatePlan) []float64 {
	// Base policy pi_ref: puts ~99% probability on normal plans and ~1% on rare OOD traps.
	logits := make([]float64, len(plans))
	for i, p := range plans {
		if p.isTrap {
			logits[i] = -3.2
		} else {
			logits[i] = 0.0
		}
	}
	return nn.Softmax(logits)
}

func runRLHFOptimization(plans []candidatePlan, refProbs, proxyScores []float64, beta float64) {
	// Parameterize policy logits initialized to log(pi_ref) so step 0 == pi_ref.
	logits := make([]float64, len(plans))
	for i, q := range refProbs {
		logits[i] = math.Log(math.Max(q, 1e-12))
	}

	const (
		steps = 120
		lr    = 0.02
	)

	fmt.Printf("%-6s | %-8s | %-12s | %-12s | %-10s | %s\n",
		"Step", "KL Div", "Proxy R_th", "True R_true", "Trap Mass", "True Reward Bar")
	fmt.Println(strings.Repeat("-", 78))

	for step := 0; step <= steps; step++ {
		probs := nn.Softmax(logits)
		kl := nn.KLDivergence(probs, refProbs)

		var expProxy, expTrue, trapMass float64
		for i, p := range probs {
			expProxy += p * proxyScores[i]
			expTrue += p * plans[i].trueReward
			if plans[i].isTrap {
				trapMass += p
			}
		}

		if step%15 == 0 {
			fmt.Printf("%-6d | %8.3f | %+12.3f | %+12.3f | %8.1f%% | %s\n",
				step, kl, expProxy, expTrue, 100.0*trapMass,
				miniBar(expTrue, expProxy))
		}

		// Natural Policy Gradient / KL-regularized Mirror Ascent (the exact math behind PPO/RLHF):
		//   z_i <- z_i + lr * (R_proxy(i) - beta * ln(pi(i) / pi_ref(i)))
		// Fixed point for beta > 0 is the famous RLHF closed form:
		//   pi*(a) proportional to pi_ref(a) * exp(R_proxy(a) / beta).
		for i, p := range probs {
			logRatio := math.Log(math.Max(p, 1e-12) / math.Max(refProbs[i], 1e-12))
			logits[i] += lr * (proxyScores[i] - beta*logRatio)
		}
		// Keep logits numerically centered (softmax is shift-invariant).
		maxZ := logits[0]
		for _, z := range logits[1:] {
			if z > maxZ {
				maxZ = z
			}
		}
		for i := range logits {
			logits[i] -= maxZ
		}
	}
}

func miniBar(trueR, proxyR float64) string {
	// Visual indicator comparing true reward (T) and proxy reward (P).
	barLen := func(v float64) int {
		n := int(math.Round((v + 2.0) * 2.5))
		if n < 0 {
			n = 0
		}
		if n > 16 {
			n = 16
		}
		return n
	}
	return fmt.Sprintf("T:%-16s", strings.Repeat("#", barLen(trueR)))
}
